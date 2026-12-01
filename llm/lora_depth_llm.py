"""
Сколько Transformer-блоков адаптировать LoRA — версия для decoder-only LLM (Qwen2.5-0.5B-Instruct).

Задача: SST-2 в LLM-постановке. Модель получает инструкцию и отзыв в формате чата
и должна ответить одним словом: "positive" или "negative".
  * обучение: causal LM loss только на токенах ответа ассистента;
  * оценка: для каждого примера считаем log p("positive" | промпт) и log p("negative" | промпт),
    предсказание = вариант с большей вероятностью (никакой генерации и парсинга текста).

Варианты (--mode):
  zeroshot : модель без адаптации, только оценка                       -> нижний baseline
  lora     : LoRA в доле --fraction блоков (последних или первых, --position)
  full     : полный fine-tuning всех весов                              -> верхний ориентир

Пример:
  python lora_depth_llm.py --mode lora --fraction 0.5 --seed 0
"""
import argparse
import csv
import json
import os
import random
import time
import urllib.request

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

SST2_URL = "https://raw.githubusercontent.com/clairett/pytorch-sentiment-classification/master/data/SST2/{}.tsv"
LABELS = ["negative", "positive"]          # индекс = метка в SST-2
INSTRUCTION = ("Classify the sentiment of the movie review. "
               "Answer with one word: positive or negative.\n\nReview: {text}")


# ----------------------------------------------------------------------------- data
def load_sst2(data_dir):
    """SST-2 (sentence level, binary): train 6920 / dev 872 / test 1821, с метками у test."""
    os.makedirs(data_dir, exist_ok=True)
    splits = {}
    for split in ("train", "dev", "test"):
        path = os.path.join(data_dir, f"{split}.tsv")
        if not os.path.exists(path):
            urllib.request.urlretrieve(SST2_URL.format(split), path)
        texts, labels = [], []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line:
                    text, label = line.rsplit("\t", 1)
                    texts.append(text)
                    labels.append(int(label))
        splits[split] = (texts, labels)
    return splits


def prompt_ids(tok, text):
    """Токены промпта до начала ответа ассистента (chat template модели)."""
    msgs = [{"role": "user", "content": INSTRUCTION.format(text=text)}]
    if tok.chat_template:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:  # запасной вариант для моделей без chat template
        s = msgs[0]["content"] + "\nAnswer:"
    return tok(s, add_special_tokens=False)["input_ids"]


def answer_ids(tok, label):
    """Токены ответа: слово метки + конец реплики ассистента."""
    end = "<|im_end|>" if tok.chat_template and "<|im_end|>" in tok.get_vocab() else (tok.eos_token or "")
    return tok(" " + LABELS[label] if not tok.chat_template else LABELS[label] + end,
               add_special_tokens=False)["input_ids"]


def encode(tok, texts, labels, max_len):
    """Для каждого примера: промпт + оба варианта ответа (нужны и для обучения, и для оценки)."""
    items = []
    for text, y in zip(texts, labels):
        r = tok(text, add_special_tokens=False)["input_ids"]
        if len(r) > max_len:  # обрезаем сам отзыв, а не инструкцию (в SST-2 таких почти нет)
            text = tok.decode(r[:max_len])
        p = prompt_ids(tok, text)
        items.append({"prompt": p, "answers": [answer_ids(tok, 0), answer_ids(tok, 1)], "label": y})
    return items


def pad_batch(seqs, masks, pad_id):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    for i, (s, m) in enumerate(zip(seqs, masks)):   # правый padding
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        lab[i, :len(s)] = torch.tensor([t if keep else -100 for t, keep in zip(s, m)])
    return ids, att, lab


def train_collate(pad_id):
    def f(batch):
        seqs, masks = [], []
        for b in batch:
            a = b["answers"][b["label"]]
            seqs.append(b["prompt"] + a)
            masks.append([0] * len(b["prompt"]) + [1] * len(a))   # loss только на ответе
        ids, att, lab = pad_batch(seqs, masks, pad_id)
        return {"input_ids": ids, "attention_mask": att, "labels": lab}
    return f


# ----------------------------------------------------------------------------- model
def select_layers(n_layers, fraction, position):
    k = max(1, round(n_layers * fraction))
    return list(range(n_layers - k, n_layers)) if position == "last" else list(range(k))


def build_model(args, device):
    dtype = torch.float32  # веса в fp32, вычисления в fp16 через autocast (T4 не поддерживает bf16)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.base_param_count = sum(p.numel() for p in model.parameters())
    n_layers = model.config.num_hidden_layers
    layers = []
    if args.mode == "zeroshot":
        for p in model.parameters():
            p.requires_grad = False
    elif args.mode == "lora":
        layers = select_layers(n_layers, args.fraction, args.position)
        cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
            # все линейные слои блока: внимание (q, k, v, o) и MLP (gate, up, down)
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            layers_to_transform=layers,
            layers_pattern="layers",
        )
        base = model.base_param_count
        model = get_peft_model(model, cfg)
        model.base_param_count = base
    if args.grad_ckpt and args.mode != "zeroshot":
        model.gradient_checkpointing_enable()
        if args.mode == "lora":
            model.enable_input_require_grads()
    model.to(device)
    return model, n_layers, layers


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model, items, tok, device, batch_size):
    """accuracy и средний NLL правильного ответа; предсказание = argmax log p(ответ | промпт).

    Экономия памяти: полные логиты [batch, длина, 151k словаря] на T4 не помещаются (OOM),
    поэтому прогоняем только тело модели, а lm_head применяем лишь к позициям токенов ответа.
    """
    model.eval()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model  # LoRA уже встроена в слои
    correct, nll_sum = 0, 0.0
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        scores = []
        for lab in (0, 1):
            seqs = [b["prompt"] + b["answers"][lab] for b in chunk]
            masks = [[0] * len(b["prompt"]) + [1] * len(b["answers"][lab]) for b in chunk]
            ids, att, labs = pad_batch(seqs, masks, tok.pad_token_id)
            ids, att, labs = ids.to(device), att.to(device), labs.to(device)
            tgt = labs[:, 1:]
            m = tgt != -100                                  # позиции, предсказывающие токены ответа
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                h = base.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
                logits = base.lm_head(h[m]).float()          # [число токенов ответа, словарь]
            tok_lp = torch.log_softmax(logits, -1).gather(-1, tgt[m].unsqueeze(-1)).squeeze(-1)
            rows = m.nonzero()[:, 0]
            s = torch.zeros(len(chunk), device=device).index_add_(0, rows, tok_lp)
            scores.append(s)                                 # log p(весь ответ | промпт)
        scores = torch.stack(scores, -1)           # [batch, 2]
        y = torch.tensor([b["label"] for b in chunk], device=device)
        correct += (scores.argmax(-1) == y).sum().item()
        nll_sum += -scores.gather(-1, y.unsqueeze(-1)).sum().item()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return correct / len(items), nll_sum / len(items)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--mode", choices=["zeroshot", "lora", "full"], default="lora")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--position", choices=["last", "first"], default="last")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="по умолчанию: 2e-4 для lora, 1e-5 для full")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=128, help="макс. длина отзыва в токенах")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (экономит память, медленнее)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default="data/sst2")
    ap.add_argument("--out", default="results_llm/results.csv")
    ap.add_argument("--skip_existing", action="store_true", help="пропустить запуск, если он уже есть в --out")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 1e-5 if args.mode == "full" else 2e-4

    if args.skip_existing and os.path.exists(args.out):
        # продолжение сетки после обрыва Colab: такой запуск уже есть в CSV
        with open(args.out) as f:
            for r in csv.DictReader(f):
                same_pos = r["position"] == (args.position if args.mode == "lora" else "")
                same_frac = args.mode != "lora" or abs(float(r["fraction"]) - args.fraction) < 1e-6
                if r["mode"] == args.mode and same_pos and same_frac and int(r["seed"]) == args.seed:
                    print(f"skip: {args.mode} {args.position} {args.fraction} seed={args.seed} уже посчитан")
                    return
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data = load_sst2(args.data_dir)
    train = encode(tok, *data["train"], args.max_len)
    dev = encode(tok, *data["dev"], args.max_len)
    test = encode(tok, *data["test"], args.max_len)

    model, n_layers, layers = build_model(args, device)
    trainable = count_params(model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    history, best = [], None
    t0 = time.time()
    if args.mode == "zeroshot":
        dev_acc, dev_nll = evaluate(model, dev, tok, device, args.eval_batch_size)
        test_acc, test_nll = evaluate(model, test, tok, device, args.eval_batch_size)
        best = {"dev_acc": dev_acc, "dev_nll": dev_nll, "test_acc": test_acc, "test_nll": test_nll, "best_epoch": 0}
        print(f"[zero-shot] dev_acc={dev_acc:.4f} test_acc={test_acc:.4f}", flush=True)
    else:
        g = torch.Generator().manual_seed(args.seed)
        dl = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        collate_fn=train_collate(tok.pad_token_id), generator=g)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        steps = args.epochs * len(dl)
        warm = int(0.06 * steps)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best = {"dev_acc": -1}
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0
            for b in dl:
                b = {k: v.to(device) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = model(**b).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
                tr_loss += loss.item()
            dev_acc, dev_nll = evaluate(model, dev, tok, device, args.eval_batch_size)
            history.append({"epoch": ep, "train_loss": tr_loss / len(dl), "dev_acc": dev_acc, "dev_nll": dev_nll})
            print(f"[ep {ep}] train_loss={tr_loss/len(dl):.4f} dev_acc={dev_acc:.4f} dev_nll={dev_nll:.4f}", flush=True)
            if dev_acc > best["dev_acc"]:
                # эпоха выбирается по dev, test считается только для неё
                test_acc, test_nll = evaluate(model, test, tok, device, args.eval_batch_size)
                best = {"dev_acc": dev_acc, "dev_nll": dev_nll, "test_acc": test_acc, "test_nll": test_nll, "best_epoch": ep}
    train_time = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    frac = {"zeroshot": 0.0, "full": 1.0}.get(args.mode, len(layers) / n_layers)
    row = {
        "model": args.model.rstrip("/").split("/")[-1], "mode": args.mode,
        "position": args.position if args.mode == "lora" else "", "fraction": round(frac, 4),
        "n_layers_adapted": len(layers) if args.mode == "lora" else (n_layers if args.mode == "full" else 0),
        "n_layers": n_layers, "layers": " ".join(map(str, layers)),
        "rank": args.rank if args.mode == "lora" else "", "lr": args.lr if args.mode != "zeroshot" else "",
        "epochs": args.epochs if args.mode != "zeroshot" else 0, "seed": args.seed,
        "trainable_params": trainable, "base_params": model.base_param_count,
        "trainable_pct": round(100 * trainable / model.base_param_count, 4),
        "train_time_s": round(train_time, 1), "peak_mem_gb": round(peak_mem, 2), "device": str(device),
        **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in best.items()},
        "history": json.dumps(history),
    }
    print(json.dumps({k: v for k, v in row.items() if k != "history"}, ensure_ascii=False))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
