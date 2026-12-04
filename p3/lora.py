"""
Step 2: LoRA fine-tuning of Qwen2.5-0.5B-Instruct as an emoji classifier.

The model sees the same multiple-choice prompt as in prompting (common.INSTRUCTION) and is trained to put
the right answer letter (A..T) next. Loss = cross-entropy on that one answer token (the prompt is not trained on).
Prediction = the most likely of the 20 letters (common.score), so outputs are never unparseable.

One call = one run: train (unless --r 0, which evaluates the untouched base model), score dev (+ test with
--eval_test), save predictions, adapter and one line in runs.jsonl. Finished runs are skipped, so a disconnected
Colab session can simply be re-run.

    python p3/lora.py --name r8_attn --r 8 --targets attn --out OUT [--eval_test]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C

TARGETS = {"attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
           "attn_mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


def train(model, tok, texts, labels, args):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                                             target_modules=TARGETS[args.targets], bias="none", task_type="CAUSAL_LM"))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_trainable:,} ({100 * n_trainable / sum(p.numel() for p in model.parameters()):.2f}%)")

    lid = torch.tensor(C.letter_ids(tok), device=model.device)
    steps = args.epochs * math.ceil(len(texts) / args.batch)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    rng = np.random.default_rng(args.seed)

    model.train()
    step, losses, t0 = 0, [], time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(texts))
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            batch = C.encode(tok, [texts[j] for j in idx]).to(model.device)
            target = lid[torch.as_tensor(labels[idx], device=model.device)]
            loss = torch.nn.functional.cross_entropy(C.next_token_logits(model, batch), target)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0 or step == steps:
                print(f"epoch {epoch + 1} step {step}/{steps}  loss {np.mean(losses[-50:]):.3f}  "
                      f"{(time.time() - t0) / step:.2f}s/step", flush=True)
    return model, n_trainable, losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, help="output folder (e.g. on Google Drive)")
    ap.add_argument("--model", default=C.MODEL_ID)
    ap.add_argument("--r", type=int, default=8, help="LoRA rank; 0 = no training (base model, 0-shot)")
    ap.add_argument("--targets", choices=list(TARGETS), default="attn")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--n_train", type=int, default=10000, help="random training tweets (official train has 45k)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_test", action="store_true", help="also score the test subset (final runs only)")
    args = ap.parse_args()

    out = Path(args.out)
    system = f"lora_{args.name}" if args.r else args.name
    wanted = ["dev"] + (["test"] if args.eval_test else [])
    todo = [s for s in wanted if not (out / "preds" / f"{system}__{s}.npz").exists()]
    if not todo:
        print(f"{system}: already done, skipping")
        return

    data = C.load_data()
    subsets = C.load_subsets(data)
    model, tok = C.load_model(args.model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    record = {"system": system, "config": vars(args)}   # resumed runs add a line; readers merge per system
    adapter_dir = out / "adapters" / system
    if args.r and (adapter_dir / "adapter_config.json").exists():
        from peft import PeftModel
        print(f"loading trained adapter from {adapter_dir}")
        model = PeftModel.from_pretrained(model, adapter_dir).to(model.device)
    elif args.r:
        texts, labels = data["train"]
        idx = np.random.default_rng(args.seed).choice(len(labels), min(args.n_train, len(labels)), replace=False)
        t0 = time.time()
        model, n_trainable, losses = train(model, tok, [texts[i] for i in idx], labels[idx], args)
        record.update(n_trainable=n_trainable, train_seconds=round(time.time() - t0),
                      train_loss_last100=float(np.mean(losses[-100:])))
        model.save_pretrained(adapter_dir)
        print(f"training took {record['train_seconds'] / 60:.1f} min; adapter saved to {adapter_dir}")

    for split in todo:
        texts, y, ids = subsets[split]
        t0 = time.time()
        probs = C.score(model, tok, texts)
        C.save_preds(out, f"{system}__{split}", ids, y, probs)
        res = C.evaluate(y, probs.argmax(1))
        record[split] = res
        record[f"{split}_seconds"] = round(time.time() - t0)
        print(f"{system} {split}: macro-F1 {100 * res['macro_f1']:.1f} "
              f"[{100 * res['ci95'][0]:.1f}, {100 * res['ci95'][1]:.1f}]  acc {100 * res['accuracy']:.1f}")
    record["peak_gpu_gb"] = C.peak_memory_gb()
    C.log_run(out, record)


if __name__ == "__main__":
    main()
