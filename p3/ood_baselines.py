"""
Step 4a, baselines: the Project 1 and 2 models on the out-of-domain sets.

No P1/P2 models were saved, so each is retrained once on the full training set with its final settings,
then scored on our test subset (in-domain reference) and on every data/ood_*.jsonl set:
  - p1_bow:  P1's BPE (16k, leak-cleaned) bag-of-words + bigrams, logistic regression
  - p2_gru:  P2's final model: bidirectional GRU (128), frozen GloVe Twitter 200d, mean+max readout, word dropout 0.25
Runs on CPU in a few minutes. Needs the P1 and P2 code next to this repo (~/NLP/nlp1-emoji, ~/NLP/nlp1-project2);
run it with the Project 2 environment:

    ../nlp1-project2/.venv/bin/python p3/ood_baselines.py
Steps 4b/4c (paraphrase and stress sets, same models, written to their own folder):
    ../nlp1-project2/.venv/bin/python p3/ood_baselines.py --sets "stress_*.jsonl" "para_*.jsonl" --out results/step4bc
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
P1, P2 = HERE.parent / "nlp1-emoji", HERE.parent / "nlp1-project2"
sys.path[:0] = [str(HERE), str(P1), str(P2)]

import torch  # noqa: E402

torch.set_num_threads(2)      # keep the laptop usable

from p3 import common as C  # noqa: E402

OUT = HERE / "results" / "step4a"
GRU = {"cell": "gru", "emb": "frozen", "hidden": 128, "bidir": True, "readout": "meanmax", "word_drop": 0.25, "lr": 1e-3}


def ood_sets(patterns=("ood_*.jsonl",)):
    sets = {}
    for f in sorted(f for pat in patterns for f in (HERE / "data").glob(pat)):
        rows = [json.loads(l) for l in open(f)]
        sets[f.stem] = ([r["text"] for r in rows], C.np.array([r["label"] for r in rows]))
    return sets


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["ood_*.jsonl"], help="glob patterns in data/")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)

    data = C.load_data()
    test_texts, test_y, test_ids = C.load_subsets(data)["test"]
    conds = {"test": (test_texts, test_y), **ood_sets(args.sets)}
    train_texts, train_y = data["train"]

    def save(system, scores_by_cond, seconds):
        rec = {"system": system, "train_seconds": round(seconds)}
        for cond, probs in scores_by_cond.items():
            y = conds[cond][1]
            ids = test_ids if cond == "test" else C.np.arange(len(y))
            C.save_preds(OUT, f"{system}__{cond}", ids, y, probs)
            rec[cond] = C.evaluate(y, probs.argmax(1))
            print(f"{system} {cond}: macro-F1 {100 * rec[cond]['macro_f1']:.1f}", flush=True)
        C.log_run(OUT, rec)

    # P1: bag of words + bigrams, logistic regression
    from tokenizers import Tokenizer
    from project.lib import BagOfNgrams, LogLinear
    t0 = time.time()
    tok = Tokenizer.from_file(str(P1 / "results" / "project" / "tokenizer_vs16000_clean.json"))
    enc = BagOfNgrams(tok, train_texts)
    model = LogLinear(seed=0).fit(enc.transform(train_texts), train_y)
    save("p1_bow", {c: model.predict_proba(enc.transform(t)) for c, (t, _) in conds.items()}, time.time() - t0)

    # P2: final GRU. Vocabulary = GloVe words seen in any text (as in P2); embeddings are frozen, so no labels leak.
    from p2.common import load_embeddings
    from p2.step4_rnn import RNNClassifier, Vocab
    emb = load_embeddings("glove200")
    vocab = Vocab(emb, [data[s][0] for s in data] + [t for t, _ in conds.values()])
    for seed in (0, 1, 2):
        t0 = time.time()
        clf = RNNClassifier(vocab, GRU, seed)
        clf.fit(vocab.encode(train_texts), train_y)
        save(f"p2_gru_s{seed}", {c: clf.predict_proba(vocab.encode(t)) for c, (t, _) in conds.items()}, time.time() - t0)


if __name__ == "__main__":
    main()
