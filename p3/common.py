"""
Shared helpers for Project 3: data, fixed subsets, the prompt, LLM scoring, metrics, saving predictions.

Everyone uses this file, so prompting (step 1), LoRA (step 2) and the robustness tests (step 4) are scored the same
way on the same tweets. Data handling is identical to Projects 1 and 2 (same dataset, same leak removal), so P1/P2
test predictions (full 50k test set) can be re-scored on our test subset by index.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits.json"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"          # same model as the course tutorial

EMOJIS = ["❤", "😍", "😂", "💕", "🔥", "😊", "😎", "✨", "💙", "😘",
          "📷", "🇺🇸", "☀", "💜", "😉", "💯", "😁", "🎄", "📸", "😜"]   # label 0..19
NAMES = ["red heart", "smiling face with heart-eyes", "face with tears of joy", "two hearts", "fire",
         "smiling face with smiling eyes", "smiling face with sunglasses", "sparkles", "blue heart",
         "face blowing a kiss", "camera", "United States flag", "sun", "purple heart", "winking face",
         "hundred points", "beaming face with smiling eyes", "Christmas tree", "camera with flash",
         "winking face with tongue"]
LETTERS = [chr(ord("A") + i) for i in range(20)]  # label i <-> letter A..T

# ------------------------------------------------------------------------------------------
# Data (same as Projects 1 and 2: TweetEval emoji, U+FE0F label leak removed from every split)
# ------------------------------------------------------------------------------------------

def clean_leak(text):
    return " ".join(text.replace("\ufe0f", " ").split())


def load_data():
    """Returns dict split -> (list of texts, np.array of labels) for train / validation / test."""
    from datasets import load_dataset
    d = load_dataset("cardiffnlp/tweet_eval", "emoji")
    return {s: ([clean_leak(t) for t in d[s]["text"]], np.array(d[s]["label"]))
            for s in ("train", "validation", "test")}


def make_splits(data, n_dev=1000, n_test=2000, seed=0):
    """Stratified fixed subsets: dev from the official validation set, test from the official test set."""
    from sklearn.model_selection import train_test_split
    out = {}
    for name, split, n in (("dev", "validation", n_dev), ("test", "test", n_test)):
        y = data[split][1]
        ids, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
        out[name] = sorted(int(i) for i in ids)
    out["info"] = f"dev: {n_dev} of validation, test: {n_test} of test, stratified, seed {seed}"
    return out


def load_subsets(data=None):
    """Returns dict with 'dev' and 'test' -> (texts, labels, ids); ids index the official split."""
    data = data or load_data()
    splits = json.loads(SPLITS.read_text())
    out = {}
    for name, split in (("dev", "validation"), ("test", "test")):
        ids = np.array(splits[name])
        texts, y = data[split]
        out[name] = ([texts[i] for i in ids], y[ids], ids)
    return out

# ------------------------------------------------------------------------------------------
# Prompt: classification as a multiple-choice question, answer = one letter (A..T)
# ------------------------------------------------------------------------------------------

INSTRUCTION = ("You are a bot that predicts which emoji was attached to a tweet.\n"
               "The options are:\n"
               + "\n".join(f"({l}) {e} {n}" for l, e, n in zip(LETTERS, EMOJIS, NAMES))
               + "\nJust respond with the letter of the emoji (A-T).")


def add_examples(instruction, examples):
    """Few-shot, in the tutorial's format: examples appended to the system instruction.
    examples: list of (text, label)."""
    if not examples:
        return instruction
    shots = "".join(f"Input: {t}\nAnswer: {LETTERS[l]}\n" for t, l in examples)
    return instruction + "\n\nHere are some examples of inputs and outputs:\n" + shots


def messages(text, instruction=INSTRUCTION):
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": f"Input: {text}\nAnswer:"}]

# ------------------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------------------

def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id=MODEL_ID, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device())   # fp32 weights; autocast below
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).to(device())
    return model, tok


def letter_ids(tok):
    ids = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
    assert all(len(i) == 1 for i in ids), "every letter must be a single token"
    return [i[0] for i in ids]


def encode(tok, texts, instruction=INSTRUCTION, max_tweet_chars=280):
    """Chat-formatted prompts ending right where the assistant's answer starts. Left-padded batch."""
    prompts = [tok.apply_chat_template(messages(t[:max_tweet_chars], instruction), tokenize=False,
                                       add_generation_prompt=True) for t in texts]
    return tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)


def next_token_logits(model, batch):
    """Logits of the token after the prompt, shape (batch, vocab). Position ids from the mask, so left padding is safe."""
    mask = batch["attention_mask"]
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        out = model(input_ids=batch["input_ids"], attention_mask=mask, position_ids=pos, logits_to_keep=1)
    return out.logits[:, -1].float()


@torch.no_grad()
def score(model, tok, texts, instruction=INSTRUCTION, batch_size=32, progress=True):
    """Probabilities over the 20 answer letters, shape (n, 20). No sampling, never unparseable.
    predict = score(...).argmax(1)."""
    from tqdm.auto import tqdm
    model.eval()
    lid = torch.tensor(letter_ids(tok))
    probs = []
    for i in tqdm(range(0, len(texts), batch_size), disable=not progress, desc="scoring"):
        batch = encode(tok, texts[i:i + batch_size], instruction).to(model.device)
        logits = next_token_logits(model, batch)[:, lid.to(model.device)]
        probs.append(torch.softmax(logits, -1).cpu().numpy())
    return np.concatenate(probs)


def parse_letter(output):
    """For free generation (e.g. sampling experiments): first answer letter -> label, -1 if unparseable."""
    s = output.strip().lstrip("(").upper()
    return LETTERS.index(s[0]) if s and s[0] in LETTERS else -1

# ------------------------------------------------------------------------------------------
# Metrics: macro-F1 with a bootstrap 95% CI over the evaluated tweets
# ------------------------------------------------------------------------------------------

def macro_f1(y, p):
    """Averaged over the emojis that occur in gold or predictions (sklearn's default); an emoji absent from both
    (possible in small OOD sets) is skipped instead of counting as F1 = 0. Unparseable answers (-1) count as wrong
    but are not a 21st class (sklearn's default would add -1 to the average with F1 = 0)."""
    labels = sorted((set(np.asarray(y).tolist()) | set(np.asarray(p).tolist())) - {-1})
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0)) if labels else 0.0


def evaluate(y, p, n_boot=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    boots = [macro_f1(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return {"macro_f1": macro_f1(y, p), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "accuracy": float(accuracy_score(y, p)), "unparseable": float(np.mean(p < 0)), "n": int(len(y))}


def paired_bootstrap(y, p_a, p_b, n_boot=1000, seed=0):
    """Difference macro-F1(a) - macro-F1(b) on the same tweets: mean, 95% CI, P(a better)."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(macro_f1(y[i], p_a[i]) - macro_f1(y[i], p_b[i]))
    d = np.array(d)
    return {"diff": macro_f1(y, p_a) - macro_f1(y, p_b), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_a_better": float(np.mean(d > 0))}

# ------------------------------------------------------------------------------------------
# Saving: one .npz per system x condition, one line per run in runs.jsonl
# ------------------------------------------------------------------------------------------

def save_preds(out_dir, name, ids, gold, probs=None, pred=None):
    """name = '<system>__<condition>', e.g. 'lora_r16_attn__test' or 'fewshot_k5_s0__dev'."""
    pred = probs.argmax(1) if pred is None else pred
    path = Path(out_dir) / "preds" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=ids, gold=gold, pred=pred, **({"probs": probs} if probs is not None else {}))
    return path


def load_preds(path):
    return dict(np.load(path))


def log_run(out_dir, record):
    """Append one run (config, scores, resources) to runs.jsonl."""
    record = {"time": time.strftime("%Y-%m-%d %H:%M"), "device": gpu_name(), **record}
    with open(Path(out_dir) / "runs.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else device()


def peak_memory_gb():
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
