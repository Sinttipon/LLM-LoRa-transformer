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


def answer_logits(model, ids, att, labs):
    """Логиты только на позициях, предсказывающих токены ответа.

    Полные логиты [batch, длина, 151k словаря] занимают гигабайты и съедают ~четверть
    вычислений (lm_head = 136M параметров), а нужны лишь 2 позиции на пример. Поэтому
    прогоняем тело модели и применяем lm_head только к этим позициям. Результат (loss,
    log p ответа) тот же, что при обычном model(...).logits.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model  # LoRA уже встроена в слои
    h = base.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = labs[:, 1:]
    m = tgt != -100
    return base.lm_head(h[m]).float(), tgt[m], m


@torch.no_grad()
def evaluate(model, items, tok, device, batch_size):
    """accuracy и средний NLL правильного ответа; предсказание = argmax log p(ответ | промпт)."""
    model.eval()
    correct, nll_sum = 0, 0.0
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        scores = []
        for lab in (0, 1):
            seqs = [b["prompt"] + b["answers"][lab] for b in chunk]
            masks = [[0] * len(b["prompt"]) + [1] * len(b["answers"][lab]) for b in chunk]
            ids, att, labs = pad_batch(seqs, masks, tok.pad_token_id)
            ids, att, labs = ids.to(device), att.to(device), labs.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, tgt, m = answer_logits(model, ids, att, labs)
            tok_lp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            rows = m.nonzero()[:, 0]
            scores.append(torch.zeros(len(chunk), device=device).index_add_(0, rows, tok_lp))  # log p(ответ | промпт)
        scores = torch.stack(scores, -1)           # [batch, 2]
        y = torch.tensor([b["label"] for b in chunk], device=device)
        correct += (scores.argmax(-1) == y).sum().item()
        nll_sum += -scores.gather(-1, y.unsqueeze(-1)).sum().item()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return correct / len(items), nll_sum / len(items)


# ----------------------------------------------------------------------------- checkpoint
def save_ckpt(path, model, opt, sched, scaler, state):
    """Состояние запуска на диск (Drive): обучаемые веса, оптимизатор, RNG, прогресс."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ck = {
        "trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
        "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        **state,
    }
    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)   # атомарная замена: обрыв во время записи не портит старый чекпоинт


def load_ckpt(path, model, opt, sched, scaler):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in ck["trainable"].items():
            params[n].copy_(t)
    opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    torch.set_rng_state(ck["rng"]["torch"]); np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["random"])
    if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
    return ck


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
    ap.add_argument("--ckpt_minutes", type=float, default=5.0,
                    help="как часто сохранять чекпоинт LoRA-запуска (минуты); 0 = не сохранять")
    ap.add_argument("--ckpt_full", action="store_true",
                    help="чекпоинты и для full fine-tuning (~6 ГБ на Drive за раз, медленно)")
    ap.add_argument("--log_every", type=int, default=25, help="печатать прогресс каждые N шагов")
    ap.add_argument("--allow_cpu", action="store_true", help="разрешить обучение без GPU (очень медленно)")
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
    if device.type == "cpu" and args.mode != "zeroshot" and not args.allow_cpu:
        raise SystemExit("[error] GPU не найден: Runtime -> Change runtime type -> T4 GPU, затем перезапусти шаги 0-2. "
                         "На CPU один запуск шёл бы часами.")
    print(f"[start] {args.mode} {args.position if args.mode == 'lora' else ''} {args.fraction if args.mode == 'lora' else ''} "
          f"seed={args.seed} на {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)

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
        n_batches = (len(train) + args.batch_size - 1) // args.batch_size
        collate = train_collate(tok.pad_token_id)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        steps = args.epochs * n_batches
        warm = int(0.06 * steps)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best, step, tr_loss, elapsed0 = {"dev_acc": -1}, 0, 0.0, 0.0

        # чекпоинт лежит рядом с results.csv (на Drive), имя = конфигурация запуска
        run_id = f"{args.mode}_{args.position if args.mode == 'lora' else 'all'}_{args.fraction if args.mode == 'lora' else 1.0}_s{args.seed}"
        ckpt = os.path.join(os.path.dirname(args.out) or ".", "ckpt", run_id + ".pt")
        use_ckpt = args.ckpt_minutes > 0 and (args.mode == "lora" or args.ckpt_full)
        if use_ckpt and os.path.exists(ckpt):
            ck = load_ckpt(ckpt, model, opt, sched, scaler)
            best, step, tr_loss, history, elapsed0 = ck["best"], ck["step"], ck["tr_loss"], ck["history"], ck["elapsed"]
            print(f"[resume] {run_id}: продолжаю с шага {step}/{steps} (уже {elapsed0/60:.1f} мин)", flush=True)
        t0 = time.time() - elapsed0
        last_save = time.time()

        while step < steps:
            ep, k = step // n_batches + 1, step % n_batches
            if k == 0:
                tr_loss = 0.0
            model.train()
            # порядок примеров эпохи зависит только от (seed, эпоха) -> после обрыва тот же порядок
            perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed * 1000 + ep)).tolist()
            for k in range(k, n_batches):
                b = collate([train[j] for j in perm[k * args.batch_size:(k + 1) * args.batch_size]])
                b = {kk: v.to(device) for kk, v in b.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    logits, tgt, _ = answer_logits(model, b["input_ids"], b["attention_mask"], b["labels"])
                    loss = torch.nn.functional.cross_entropy(logits, tgt)  # = causal LM loss на токенах ответа
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
                tr_loss += loss.item()
                step += 1
                if step % args.log_every == 0:
                    el = time.time() - t0
                    print(f"[step {step}/{steps}] ep {ep} loss={tr_loss/(k+1):.4f} "
                          f"прошло {el/60:.1f} мин, осталось ~{el/step*(steps-step)/60:.1f} мин", flush=True)
                if use_ckpt and time.time() - last_save > args.ckpt_minutes * 60 and step < steps:
                    save_ckpt(ckpt, model, opt, sched, scaler, {"best": best, "step": step, "tr_loss": tr_loss,
                                                                "history": history, "elapsed": time.time() - t0})
                    last_save = time.time()
            # конец эпохи: оценка на dev, выбор эпохи по dev, test только для лучшей
            dev_acc, dev_nll = evaluate(model, dev, tok, device, args.eval_batch_size)
            history.append({"epoch": ep, "train_loss": tr_loss / n_batches, "dev_acc": dev_acc, "dev_nll": dev_nll})
            print(f"[ep {ep}] train_loss={tr_loss/n_batches:.4f} dev_acc={dev_acc:.4f} dev_nll={dev_nll:.4f}", flush=True)
            if dev_acc > best["dev_acc"]:
                test_acc, test_nll = evaluate(model, test, tok, device, args.eval_batch_size)
                best = {"dev_acc": dev_acc, "dev_nll": dev_nll, "test_acc": test_acc, "test_nll": test_nll, "best_epoch": ep}
            if use_ckpt and step < steps:
                save_ckpt(ckpt, model, opt, sched, scaler, {"best": best, "step": step, "tr_loss": 0.0,
                                                            "history": history, "elapsed": time.time() - t0})
                last_save = time.time()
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
    if args.mode != "zeroshot" and os.path.exists(ckpt):
        os.remove(ckpt)   # запуск записан в CSV -> чекпоинт больше не нужен


if __name__ == "__main__":
    main()
