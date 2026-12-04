# Team guide: NLP1 Project 3 (TweetEval emoji, LLMs)

Same format as the Project 1 and 2 guides. This one starts as a **plan**: fill in the *Did* parts and the status column as we go.

**Deadline:** *(fill in)*. Deliverables: *(fill in: slides / blog / repo link)*
**Course notebook:** github.com/nlp-illc/nlp1-student/blob/main/part3/project.ipynb
**Repo:** github.com/Anaelena8/NLP-project-3
**Local folder:** `~/NLP/nlp1-project3`
**Oral:** the week after the deadline. Either of us can be asked about anything, so read the other person's part too.

---

## 1. The big picture

Same task as Projects 1 and 2: read a tweet, guess which of 20 emojis it had. Metric: **macro-F1** (every emoji counts equally).

What changes in Project 3: instead of training a classifier from scratch, we use a **pretrained LLM**, in two ways:

```
                       ┌─► prompting (0-shot / few-shot): ask the model which emoji fits    (Pravallika, step 1)
tweet ──► same LLM ────┤
                       └─► LoRA fine-tuning: train small add-on matrices on our train set   (us, step 2)

then:   compare both with P1 (bag-of-words) and P2 (GRU)                                     (us, step 3)
        stress-test them: domain shift / paraphrases / one test of our own                    (step 4, split)
        ideas to make them more robust                                                        (together, step 5)
```

The notebook's main question: LLMs cost a lot more, so **what do they do that P1/P2 could not?** Step 4 is where we
answer that, so it matters as much as the F1 numbers.

## 2. Who does what

| # | Item from the course notebook | Owner | Status |
|---|---|---|---|
| 0 | Shared setup (section 3): model, test subset, label format, `predict()` + `evaluate()` | **together** | ✅ code in `p3/common.py` (Pravallika: check section 3) |
| 1 | 0-shot and few-shot prompting: instruction, number/order/choice of examples, sampling parameters, optionally a 2nd model family | Pravallika | ⏳ |
| 2 | LoRA fine-tuning: why LoRA, hyperparameters, resource cost vs. F1 | **us** | ✅ |
| 3 | Comparisons: one results table + figures (P1, P2, prompting, LoRA) with uncertainty and resource cost | **us** (Pravallika sends her numbers in the shared format) | ⏳ |
| 4a | Domain shift: find or build out-of-domain data, run all models | **us** | ⏳ |
| 4b | Paraphrase robustness: build paraphrases, check their quality, run all models | Pravallika | ⏳ |
| 4c | Our own stress test (e.g. typos, strip hashtags/mentions, adversarial words) | Pravallika | ⏳ |
| 5 | Ideas to improve robustness + rationale for one | **together** | ⏳ |
| ★ | Extra mile (optional): test one idea from 5 (e.g. chain-of-thought, selective prediction) | whoever has time | — |
| | Write-up / slides | both, each for own parts | ⏳ |

**Why this split:** steps 1 and 2 don't depend on each other, so they run in parallel. LoRA training is the heaviest piece
(GPU time), so the extra stress test (4c) goes to Pravallika. We do the comparison (3) because we already have the
P1/P2 test predictions (`p1_test_preds/`, `test_preds/` from earlier projects).

**Order:** 0 → (1 ∥ 2) → (4a ∥ 4b ∥ 4c) → 3 → 5 → ★

Each step-4 owner runs their test on **both** pipelines (prompting and LoRA) through the shared `predict()`, plus P1/P2
where possible, so every robustness result covers every model.

---

## 3. Shared setup (implemented in `p3/common.py`; change it only together)

| Decision | What to fix | Our choice |
|---|---|---|
| Base LLM | Same instruct model for prompting **and** as the LoRA base, so the comparison is clean. Tutorial-sized (it must fit our GPU budget). Write down *why* (oral question for step 1). | **Qwen2.5-0.5B-Instruct** (`common.MODEL_ID`): the tutorial's model; fits a free Colab T4 for both inference and LoRA training. |
| Test subset | LLM inference on the full test set is slow. One **stratified** subset (e.g. ~2k tweets, fixed seed), used by everyone, saved as a file. | **2,000** tweets of the official test set, stratified, seed 0 (rarest emoji: 40 tweets). Indices in `data/splits.json`, load with `common.load_subsets()`. Indices refer to the full test set, so P1/P2 predictions can be re-scored on it. |
| Dev data | Subset of the validation set for choosing prompts / hyperparameters. **Never tune on the test subset.** | **1,000** tweets of the official validation set, stratified, seed 0 (`data/splits.json`). Training data (LoRA, few-shot examples): the official train set. |
| Label format | How the 20 emojis are shown to the model (the emoji itself? a name? a letter A–T?) and how the answer is parsed. What happens when the output is unparseable (count it as wrong, and log how often it happens). | **Multiple choice, letters A–T**, each option shown as letter + emoji + name (`common.INSTRUCTION`), tutorial-style `Input: …\nAnswer:`. Few-shot examples go into the system prompt (`common.add_examples`, the tutorial's format). Default prediction = most likely of the 20 letter tokens (`common.score`): no sampling, never unparseable. For sampling experiments: generate and parse with `common.parse_letter` (−1 = unparseable, counted wrong). |
| `predict(texts) -> labels` | One function per system, same signature, so the step-4 tests can run any model. | `common.load_model(adapter=None or path)` + `common.score(model, tok, texts, instruction)` → probabilities (n, 20); labels = `.argmax(1)`. Same call for base model, any prompt, any LoRA adapter. |
| `evaluate(gold, pred)` | Macro-F1 + bootstrap 95% CI over the test subset, plus accuracy. Same code for every number we report. | `common.evaluate(y, pred)` (1000 bootstrap resamples) and `common.paired_bootstrap(y, pred_a, pred_b)` for comparing two systems on the same tweets. |
| Predictions file | Same CSV format as P1/P2 `test_preds` (one row per tweet: id, gold, pred), one file per system × condition. | `common.save_preds(out, "<system>__<condition>", ids, gold, probs)` → `<out>/preds/<system>__<condition>.npz` (ids, gold, pred, probs), e.g. `fewshot_k5_s0__test`, `lora_r16_attn__ood`. `.npz` instead of CSV: keeps the probabilities (useful for selective prediction). |
| Resource log | For every run: GPU type, wall-clock time, peak memory, number of trainable parameters. Needed for step 3. | `common.log_run(out, {...})` → one JSON line per run in `<out>/runs.jsonl` (GPU name added automatically; `common.peak_memory_gb()` for memory). |
| Seeds | Few-shot example choice and LoRA training: ≥ 3 seeds for the main settings, so we can report variance. | Seeds 0, 1, 2. |

---

## 4. Which file does what (our code)

| File | What it does | Owner |
|---|---|---|
| `p3/common.py` | Shared: data (same leak removal as P1/P2), fixed subsets, prompt, model loading, `score`, metrics, saving | together |
| `data/splits.json` | The fixed dev (1k) and test (2k) subset indices | together |
| *(Pravallika: add)* | prompting experiments (step 1) | Pravallika |
| `p3/lora.py` | LoRA training (one run per call, resumable) + scoring; `--r 0` = base model 0-shot | us |
| `colab/step2_lora.ipynb` | Runs steps 2 and 4a (LLM part) on a free Colab T4: base 0-shot, 4-setting sweep, best × 3 seeds, best on 45k, OOD scoring | us |
| `p3/ood_build.py` | Builds the OOD sets `data/ood_instagram.jsonl`, `data/ood_youtube.jsonl` (4a) | us |
| `p3/ood.py` | Scores base model + LoRA adapters on the OOD sets (Colab) | us |
| `p3/ood_baselines.py` | Retrains P1 (BoW) and P2 (GRU, 3 seeds) on the full train set, scores test subset + OOD sets (laptop CPU, ~6 min) | us |
| | paraphrase generation + eval (4b) | Pravallika |
| | stress test (4c) | Pravallika |
| `p3/compare.py` | Step 3: table, paired bootstrap, figures → `results/step3/`; picks up every `results/*/preds/*.npz` (put step 1 results in `results/step1/`) | us |

---

## 5. Step by step: what the notebook asked and what we did

### Step 1: 0-shot and few-shot prompting (Pravallika)

**Asked:**
- Which LLM and why?
- How do you frame classification as prompting: generate the label, multiple choice, or something else?
- Does the instruction affect performance?
- Do the number, order or choice of the examples affect performance?
- Do sampling parameters affect performance?
- Optionally: a different model family of similar size.

**Plan:**
- Compare 2–3 instruction wordings at 0-shot.
- Few-shot: vary *k* (e.g. 0, 1, 5, 20 = one per emoji), order (random vs. grouped), and choice (random vs. similar tweets), each over 3 seeds.
- Sampling: greedy vs. temperature sampling; compare with scoring the 20 labels directly (no sampling at all).
- Report how often the output can't be parsed.

**Did:** *(fill in: table of settings × macro-F1 ± CI)*

**Answers:** *(fill in)*

### Step 2: LoRA fine-tuning (us)

**Asked:**
- What approach did you use and why? Sketch, briefly and intuitively, how it makes fine-tuning feasible with our resources.
- Which hyperparameters did you investigate and why? Effect on resource use? Effect on performance? Which trade-off did you settle on and why?

**Intuition to prepare for the oral:** full fine-tuning updates all weights (billions of numbers, plus optimizer state for
each). LoRA freezes them and learns, for some weight matrices, a small low-rank update `W + B·A`
(e.g. rank 8: two thin matrices instead of a full one). Far fewer trainable parameters → much less memory for gradients
and optimizer state, faster training, tiny files to save. The bet: the change needed for one task is "simple" (low-rank).

**Did:** (code `p3/lora.py`, run on a free Colab T4 with `colab/step2_lora.ipynb`; results in `results/step2/`)

- **Setup.** Qwen2.5-0.5B-Instruct, same multiple-choice prompt as prompting (options A–T). Loss = cross-entropy on the
  one answer token only (the prompt itself is not trained on). Prediction = most likely of the 20 letters, so never
  unparseable. AdamW, lr 2e-4, 5% warm-up then linear decay, batch 16, 1 epoch, LoRA alpha = 2 × rank, dropout 0.05, fp16.
- **Sweep** (rank × where LoRA goes), 10k random training tweets, scored on the 1k dev subset:

| Setting | Dev macro-F1 | Trainable params | Train time (T4) | Peak GPU memory |
|---|---|---|---|---|
| base model, no training (0-shot) | 1.2 | 0 | – | 1.5 GB |
| rank 4, attention (q, k, v, o) | 4.8 | 0.54M (0.11%) | 6.9 min | 8.1 GB |
| rank 16, attention | 5.0 | 2.2M | 6.9 min | 8.1 GB |
| rank 4, attention + MLP | 5.1 | 2.2M | 9.2 min | 10.2 GB |
| **rank 16, attention + MLP** | **11.2** | 8.8M (1.8%) | 9.2 min | 10.3 GB |

- **Best setting, 3 seeds, test subset (2k):** 12.3 / 13.2 / 10.3 → **11.9 ± 1.5**. Still undertrained: it predicted ❤
  for 76% of tweets (❤ is 22% of the data) and the loss (~2.5) was barely below guessing by emoji frequency.
- **Same setting on all 45k training tweets** (1 epoch, 2,813 steps, 41 min): **test 23.1 [21.4, 24.7]**,
  accuracy 37.6%, dev 22.8. +10.8 points over 10k tweets (paired bootstrap [+9.1, +12.5]). Loss went down to 2.13.

**Answers:**
- **Why LoRA:** full fine-tuning of 494M parameters needs gradients + two Adam states for each (≈ 4× the model in
  memory) and a full model copy per experiment. LoRA freezes the model and trains only 0.5–9M numbers: the whole
  study fits a free 16 GB T4, each adapter file is a few MB, and the base model is shared.
- **Rank and placement:** more capacity helped, but only the largest setting (rank 16 on attention + MLP) clearly moved.
  Rank alone (4 → 16 on attention) changed nothing; adding the MLP layers to rank 16 doubled dev F1.
  Placement costs more than rank: MLP adapters add 33% training time and 2 GB memory; rank barely changes either.
- **Data was the bottleneck,** not LoRA's capacity: same setting, 4.5× the data → F1 roughly doubles (11.9 → 23.1).
  With 10k tweets × 1 epoch the model mostly learned the label prior (always ❤).
- **Trade-off we settled on:** rank 16, attention + MLP, all training data. 41 min on a T4 vs. 1.7 min CPU for the P2
  GRU, for a tie in macro-F1 (+1.0, [−1.0, +3.0]) but much higher accuracy (37.6% vs ~23%).
- **Not explored (time):** learning rate, more epochs, class-weighted loss (P2's fix for the ❤ bias), multiple seeds
  for the 45k run.
- **Per emoji (45k run):** strong on 🎄 71, 🇺🇸 58, 🔥 54, ❤ 49, 😂 46, ☀ 46; zero on 💕, 😘, 😉, 😁, 😜 (it never
  predicts them). Rare, look-alike faces/hearts are where it fails, as in P1/P2.

### Step 3: comparisons (us, numbers from both)

**Asked:**
- How do the LLM approaches compare? How do you keep an eye on experimental uncertainty?
- How about P1 and P2?
- Good ways to display many results.
- Take the resource side into account (better classification vs. more resources).

**Plan:**
- One main table: system × macro-F1 (95% bootstrap CI) × accuracy × training cost × inference cost per 1k tweets × trainable params.
- P1/P2 re-scored on the **same test subset** so all numbers are comparable.
- Figure 1: F1 with CI bars per system. Figure 2: F1 vs. cost (log scale), to show the trade-off at a glance.
- Paired comparison (bootstrap over the same tweets, or the course's Bayesian tools from `analysis.py`) for the key pairs: best prompting vs. LoRA, LoRA vs. P2 GRU.

**Did:** *(fill in)*

**Answers:** *(fill in)*

### Step 4: what do LLMs do that P1/P2 can't?

#### 4a. Domain shift (us)

**Asked:** how did you get out-of-domain data (or construct it)? Motivate the choice, be critical about its quality. What did you observe?

**Plan / options:**
- Tweets from a different time or topic, or emoji-labelled text that isn't from Twitter (e.g. other social media, comments).
- If nothing suitable exists: build a small set (e.g. 200–300 items), document how, and check a sample by hand.
- Run all systems; report the **drop** from in-domain to OOD, not only the OOD score.

**Did:** *(fill in)*

#### 4b. Paraphrase robustness (Pravallika)

**Asked:** which paraphrasing approach? Does it work well / did you evaluate it? Impact on the classifiers?

**Plan:**
- Generate paraphrases (e.g. with an LLM or back-translation) for part of the test subset.
- Check quality: hand-check a sample (meaning kept? emoji still fits?), and/or an automatic similarity score.
- Report the F1 change and the **consistency**: how often each system's prediction stays the same across paraphrases.

**Did:** *(fill in)*

#### 4c. Our own stress test (Pravallika)

**Asked:** motivate another stress test, how you set it up, what you saw.

**Options:** character noise / typos; removing hashtags or @mentions (do the models rely on them?); swapping a key
word for a synonym; adding a distracting phrase (adversarial). Pick one, and explain why it's realistic for tweets.

**Did:** *(fill in)*

### Step 5: ideas to improve (together)

**Asked:** ideas (other than collecting training data for the specific attack) to improve performance, or at least to
avoid leading users into errors. For one, a short but convincing rationale.

**Candidates:** abstain when the model isn't confident (selective prediction); ensemble over paraphrases/prompts and
take the majority vote; train LoRA with augmented (noisy / paraphrased) inputs; chain-of-thought prompting.

**Our pick + rationale:** *(fill in)*

### Extra mile (optional)

Test the step-5 idea for real. *(fill in if we do it)*

---

## 6. How to run

All GPU work runs on **Google Colab** (free T4 GPU), so our laptops stay usable. Results are saved to Google Drive
(`MyDrive/nlp1-p3`); re-running skips finished runs, so a disconnect costs nothing.

- **Step 2 (LoRA):** open https://colab.research.google.com/github/Anaelena8/NLP-project-3/blob/main/colab/step2_lora.ipynb →
  *Runtime → Change runtime type → T4 GPU* → *Run all*. Downloads `results.zip` at the end.
- **Your own notebook (e.g. prompting):** start with the first two cells of `colab/step2_lora.ipynb` (clone repo, install, mount Drive), then:

```python
import sys; sys.path.insert(0, "/content/NLP-project-3")
from p3 import common as C
sub = C.load_subsets()                       # {"dev": (texts, y, ids), "test": (...)}
model, tok = C.load_model()                  # or C.load_model(adapter=".../adapters/lora_r16_attn")
texts, y, ids = sub["dev"]
instr = C.add_examples(C.INSTRUCTION, examples)   # examples = [(text, label), ...] from the train set; [] = 0-shot
probs = C.score(model, tok, texts, instr)
print(C.evaluate(y, probs.argmax(1)))
C.save_preds(OUT, "fewshot_k5_s0__dev", ids, y, probs)
```

- **Locally (CPU only, no GPU needed):** `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`

## 7. Things that went wrong (be honest about these in the oral)

*(fill in as we go: compute cuts, bugs, data problems, anything we'd do differently)*

## 8. Oral exam: likely questions

Fill in the short answers once the results are in. Each of us should be able to answer **all** of these.

| Question | Short answer |
|---|---|
| Which LLM and why? | |
| How did you turn classification into a prompt? Why that way? | |
| What did the instruction / examples / sampling change? | |
| What is LoRA, intuitively? Why does it save memory? | |
| What does the LoRA rank do? What did you pick and why? | |
| What did fine-tuning cost vs. prompting, and was it worth it? | |
| How did you handle experimental uncertainty? | |
| Is the LLM better than P1 / P2? By how much, at what cost? | |
| Where did the OOD data come from? How good is it? | |
| How did you make the paraphrases? Did you check them? | |
| Which models were most / least consistent across paraphrases? | |
| Why that stress test? What did it show? | |
| What would you do to make the models more robust? Why should it work? | |
| What do LLMs do here that P1/P2 couldn't? | |

## 9. AI-use log (add to the write-up)

| What | Tool | What we checked / changed ourselves |
|---|---|---|
| This guide (plan + split) | Claude Code | *(fill in)* |
| *(fill in)* | | |
