"""
Step 4b: paraphrases of test tweets, with an automatic quality check and a sheet for a hand check.

Which tweets. 400 tweets of the test subset, 20 per emoji (stratified, seed 0), so every emoji counts equally,
as in macro-F1. Each gets 3 paraphrases -> data/para_test.jsonl (1,200 rows; test_id links each row to its
original tweet, so predictions can be compared tweet by tweet).

How. An instruct LLM rewrites each tweet (sampling: T = 0.9, top-p 0.95, 3 samples), told to keep meaning and tone,
keep names/places/@user, stay tweet-like and add no emoji. Default paraphraser: Qwen2.5-3B-Instruct (fits a T4 in
fp16). It is a bigger sibling of our classifier, so its rewrites may be "easy" for Qwen: we say so in the write-up;
--model takes any other instruct model (e.g. HuggingFaceTB/SmolLM2-1.7B-Instruct) to check. The course used
DIPPER (11B), which does not fit a free T4.

Quality check, automatic (every paraphrase):
  - sim       cosine similarity of sentence embeddings (all-MiniLM-L6-v2) to the original: meaning kept?
  - overlap   share of the original's words that are still there: did it actually rephrase?
  - len_ratio length in words relative to the original
  - flags     identical / emoji added (stripped, a leak) / refusal or chatter / empty
  keep = sim >= 0.70 and not identical and 0.5 <= len_ratio <= 2.0 and no refusal.
  All rows are written (with "keep"); the evaluation uses kept rows only and reports how many were dropped.
Quality check, by hand: data/para_handcheck.csv, 60 random (original, paraphrase, gold emoji) pairs with empty
columns meaning_kept / emoji_still_fits / fluent (1 or 0). Fill it in (10 minutes); robustness_report.py reads it.

    python p3/paraphrase_build.py              # GPU recommended (Colab T4: ~10 minutes)
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C

SYSTEM = ("You rewrite tweets. Rewrite the tweet in different words, as a paraphrase. Keep the meaning, the tone "
          "and all facts (names, places, events, what hashtags refer to). Keep '@user' as it is. It must still read "
          "like a tweet and be about the same length. Do not add emojis. Output only the rewritten tweet.")
EMOJI = re.compile("[\U0001F1E6-\U0001F1FF\U0001F000-\U0001FAFF☀-➿⬀-⯿‍️]")
PREFIX = re.compile(r"^\s*(?:here(?:'s| is)[^:\n]*:|rewritten tweet:|paraphrase[d]?(?: tweet)?:|tweet:)\s*", re.I)
REFUSAL = re.compile(r"\b(?:I can(?:'|no)t|I'm sorry|as an AI|I cannot)\b", re.I)
N_PER_CLASS, N_PARA, MIN_SIM = 20, 3, 0.70


def pick_tweets(texts, y, ids, n_per_class=N_PER_CLASS, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for l in range(len(C.EMOJIS)):
        for j in sorted(rng.choice(np.flatnonzero(y == l), n_per_class, replace=False)):
            rows.append((texts[j], int(y[j]), int(ids[j])))
    return rows


def clean_output(text):
    """First non-empty line, minus 'Here is the rewritten tweet:'-style prefixes and quotes. Emojis are removed
    (they could leak the label); returns (text, emoji_added)."""
    line = next((l for l in text.strip().split("\n") if l.strip()), "")
    line = PREFIX.sub("", line).strip().strip('"').strip("“”").strip()
    stripped = " ".join(EMOJI.sub(" ", line).split())
    return stripped, stripped != " ".join(line.split())


def words(text):
    return re.findall(r"[\w@#']+", text.lower())


def overlap(orig, para):
    o = set(words(orig))
    return len(o & set(words(para))) / max(1, len(o))


@torch.no_grad()
def paraphrase(model, tok, texts, n=N_PARA, batch_size=16, seed=0):
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(texts), batch_size):
        msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Tweet: {t}"}]
                for t in texts[i:i + batch_size]]
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**batch, do_sample=True, temperature=0.9, top_p=0.95, max_new_tokens=96,
                             num_return_sequences=n, pad_token_id=tok.pad_token_id)
        dec = tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [dec[j * n:(j + 1) * n] for j in range(len(msgs))]
        print(f"paraphrased {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--n_per_class", type=int, default=N_PER_CLASS)
    ap.add_argument("--n_para", type=int, default=N_PARA)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    texts, y, ids = C.load_subsets()["test"]
    tweets = pick_tweets(texts, y, ids, args.n_per_class)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(C.device()).eval()
    raw = paraphrase(model, tok, [t for t, _, _ in tweets], args.n_para, args.batch_size)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows = []
    for (orig, label, test_id), outs in zip(tweets, raw):
        for k, o in enumerate(outs, 1):
            text, emoji_added = clean_output(o)
            n_o = max(1, len(words(orig)))
            rows.append({"text": text, "label": label, "test_id": test_id, "para": k, "original": orig,
                         "raw_output": o, "emoji_added": emoji_added, "refusal": bool(REFUSAL.search(o)),
                         "identical": text.lower() == orig.lower(), "overlap": round(overlap(orig, text), 3),
                         "len_ratio": round(len(words(text)) / n_o, 2)})

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=C.device())
    e_o = st.encode([r["original"] for r in rows], normalize_embeddings=True, batch_size=64)
    e_p = st.encode([r["text"] or "-" for r in rows], normalize_embeddings=True, batch_size=64)
    for r, a, b in zip(rows, e_o, e_p):
        r["sim"] = round(float(a @ b), 3)
        r["keep"] = (r["sim"] >= MIN_SIM and not r["identical"] and not r["refusal"] and bool(r["text"])
                     and 0.5 <= r["len_ratio"] <= 2.0)

    path = C.ROOT / "data" / "para_test.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    keep = [r for r in rows if r["keep"]]
    print(f"wrote {path}: {len(rows)} paraphrases of {len(tweets)} tweets, {len(keep)} kept "
          f"({100 * len(keep) / len(rows):.0f}%); median sim {np.median([r['sim'] for r in rows]):.2f}, "
          f"median word overlap {np.median([r['overlap'] for r in rows]):.2f}, "
          f"emoji added {sum(r['emoji_added'] for r in rows)}, refusals {sum(r['refusal'] for r in rows)}, "
          f"identical {sum(r['identical'] for r in rows)}")

    sample = random.Random(0).sample(rows, min(60, len(rows)))
    with open(C.ROOT / "data" / "para_handcheck.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["test_id", "para", "emoji", "original", "paraphrase", "sim", "keep",
                    "meaning_kept", "emoji_still_fits", "fluent"])
        for r in sample:
            w.writerow([r["test_id"], r["para"], C.EMOJIS[r["label"]], r["original"], r["text"], r["sim"], r["keep"],
                        "", "", ""])
    print("hand-check sheet: data/para_handcheck.csv (fill in the last three columns with 1 / 0)")


if __name__ == "__main__":
    main()
