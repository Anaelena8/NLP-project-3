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
| 1 | 0-shot and few-shot prompting: instruction, number/order/choice of examples, sampling parameters, optionally a 2nd model family | Pravallika | ⏳ code ready (`p3/prompting/`, `colab/step1_prompting.ipynb`), to run on Colab |
| 2 | LoRA fine-tuning: why LoRA, hyperparameters, resource cost vs. F1 | **us** | ⏳ code ready, running on Colab |
| 3 | Comparisons: one results table + figures (P1, P2, prompting, LoRA) with uncertainty and resource cost | **us** (Pravallika sends her numbers in the shared format) | ⏳ |
| 4a | Domain shift: find or build out-of-domain data, run all models | **us** | ⏳ |
| 4b | Paraphrase robustness: build paraphrases, check their quality, run all models | Pravallika | ⏳ code ready (`p3/paraphrase_build.py`, `p3/robustness*.py`, `colab/step4bc_robustness.ipynb`); P1/P2 need one run on Ana-Elena's laptop |
| 4c | Our own stress test (e.g. typos, strip hashtags/mentions, adversarial words) | Pravallika | ⏳ sets built (`data/stress_*.jsonl`), scoring in the same notebook as 4b |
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
| `p3/prompting/` | Step 1: prompt variants (`prompts.py`), label formats + parser (`labels.py`), scoring / generation (`llm.py`), one run (`run.py`), the experiments in order (`sweep.py`), tables + figures (`analyze.py`). Built on `common.py`: the default setting reproduces `base_0shot`. Details: `docs/step1_prompting.md` | Pravallika |
| `colab/step1_prompting.ipynb` | Runs all of step 1 on a free Colab T4: smoke test, 8 experiments on dev, final setting (`prompt_best`) on test + OOD, 3 seeds | Pravallika |
| `tests/` | Offline tests of steps 1, 4b, 4c (tiny random model, CPU, ~2 min): `pip install pytest tokenizers && python -m pytest tests -q` | Pravallika |
| `p3/lora.py` | LoRA training (one run per call, resumable) + scoring; `--r 0` = base model 0-shot | us |
| `colab/step2_lora.ipynb` | Runs all of step 2 on a free Colab T4: base 0-shot, 4-setting sweep, best × 3 seeds | us |
| | domain-shift data + eval (4a) | us |
| `p3/paraphrase_build.py` | 4b: 400 test tweets (20 per emoji) × 3 LLM paraphrases, automatic quality filter, 60-pair hand-check sheet → `data/para_test.jsonl`, `data/para_handcheck.csv` | Pravallika |
| `p3/stress_build.py`, `data/stress_*.jsonl` | 4c: the 2k test tweets without the "@ Place" check-in / without hashtags / without the `#` only / without both / with typos | Pravallika |
| `p3/robustness.py` | 4b + 4c: scores base 0-shot, best prompt and LoRA on the original, paraphrased and perturbed tweets | Pravallika |
| `p3/robustness_report.py` | 4b + 4c: F1 change (paired bootstrap), prediction consistency, cue-emoji F1, figure → `results/step4bc/` | Pravallika |
| `colab/step4bc_robustness.ipynb` | Runs 4b + 4c on a Colab T4 (after step 1) | Pravallika |
| `p3/ood_baselines.py --sets ... --out ...` | P1/P2 on any data/*.jsonl set (added `--sets`/`--out` for 4b/4c) | us |
| | comparison table + figures (step 3) | us |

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

**Did:** `p3/prompting/` + `colab/step1_prompting.ipynb` (design and reasons: `docs/step1_prompting.md`). The starting
point is the shared setup (= `base_0shot`, 1.3 macro-F1 on test). Eight experiments on the 1k dev subset, each changing
one thing and carrying the winner forward: framing (letter / emoji / name answers × scoring the 20 answers / generating),
instruction (4 wordings), k = 0–40 demos, demo choice (random / balanced / similar tweets via TF-IDF), order, inline vs.
chat-turn demos, sampling (greedy, T 0.3–1.5, top-p, 5-sample vote), other model families (SmolLM2-360M, Llama-3.2-1B,
Qwen2.5-1.5B). 3 seeds wherever the seed matters. Final setting `prompt_best` scored once on test + both OOD sets.
Tables: `results/step1/step1_summary.md`. *(fill in the key numbers after the Colab run)*

**Answers** *(draft; check every claim against the numbers before the oral)*:
- *LLM:* Qwen2.5-0.5B-Instruct, the course model and our LoRA base, so prompting vs. LoRA compares two ways of adapting
  one model; small enough to try ~70 prompt settings on a free T4. *(other families: fill in whether any prompts better)*
- *Framing:* main framing = multiple choice A–T, answered by scoring the 20 letters (never unparseable, no sampling).
  Generating and parsing tells us how much error is format-following: *(unparseable rate X% for generate)*. Emoji/name
  answers avoid the letter↔emoji mapping that small models struggle with: *(better / worse by X)*.
- *Instruction:* *(fill in: spread between the 4 wordings vs. the seed spread)*.
- *Examples:* *(fill in: F1 vs. k curve; balanced vs. random vs. similar; whether order moves the score more than the
  seed spread does)*. Expectation: similar demos help most for topical emojis (🎄, 🇺🇸, 📷 check-ins).
- *Sampling:* *(fill in)*. Expectation: sampling only adds noise for a 1-token answer; a 5-sample vote recovers part of it.
- Base 0-shot is near chance (1.3 vs. 1.8 for always-❤): the 0.5B model mostly answers the same letter.

### Step 2: LoRA fine-tuning (us)

**Asked:**
- What approach did you use and why? Sketch, briefly and intuitively, how it makes fine-tuning feasible with our resources.
- Which hyperparameters did you investigate and why? Effect on resource use? Effect on performance? Which trade-off did you settle on and why?

**Intuition to prepare for the oral:** full fine-tuning updates all weights (billions of numbers, plus optimizer state for
each). LoRA freezes them and learns, for some weight matrices, a small low-rank update `W + B·A`
(e.g. rank 8: two thin matrices instead of a full one). Far fewer trainable parameters → much less memory for gradients
and optimizer state, faster training, tiny files to save. The bet: the change needed for one task is "simple" (low-rank).

**Plan:**
- Sweep rank (e.g. 4 / 8 / 16 / 32), learning rate, epochs or training-set size, and which modules get LoRA (attention only vs. attention + MLP).
- Log trainable parameters, peak GPU memory and time for every run.
- Pick the final setting on dev; retrain with 3 seeds; evaluate once on the test subset.

**Did:** *(fill in: sweep table with F1, memory, time)*

**Answers:** *(fill in)*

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

**Did:** `p3/paraphrase_build.py`: 400 tweets of the test subset (20 per emoji, so every emoji weighs the same, as in
macro-F1) × 3 paraphrases by Qwen2.5-3B-Instruct (sampling T 0.9, top-p 0.95; told to keep meaning, tone, names, places
and `@user`, and to add no emoji). DIPPER (the tutorial's paraphraser, 11B) does not fit a free T4.
Quality, automatic: sentence-embedding similarity (MiniLM) to the original, share of words kept (did it actually
rephrase?), length ratio, flags for identical / emoji added (stripped: it would leak the label) / refusals; kept =
similarity ≥ 0.70, not identical, length ×0.5–2. Quality, by hand: 60 random pairs in `data/para_handcheck.csv`
(meaning kept / emoji still fits / fluent). Evaluation (`p3/robustness_report.py`): each paraphrase is paired with the
same system's prediction on its original tweet: F1 change with a paired bootstrap CI, **consistency** (prediction
unchanged; doesn't need the gold label) and the share of tweets where all paraphrases agree.
*(fill in: kept %, hand-check %, the table from results/step4bc/report.md)*

**Things to say about the method:** the paraphraser is a bigger Qwen, so its wording may be "familiar" to our Qwen
classifiers (a possible bias in their favour; `--model` can swap in another family). Paraphrasing a tweet can also
change which emoji fits (a rewritten joke may lose its 😂): that is what the hand check's "emoji still fits" measures,
and it bounds how much of an F1 drop is the model's fault.

#### 4c. Our own stress test (Pravallika)

**Asked:** motivate another stress test, how you set it up, what you saw.

**Options:** character noise / typos; removing hashtags or @mentions (do the models rely on them?); swapping a key
word for a synonym; adding a distracting phrase (adversarial). Pick one, and explain why it's realistic for tweets.

**Our pick: surface cues.** Half of our test tweets end in an Instagram-style location check-in ("… @ Golden Gate
Bridge", 52%) and 44% have hashtags. P2's error analysis showed the "@ Place" ending is a strong cue for 📷/📸, and
hashtags often name the topic outright (#christmas → 🎄). Question: do the models understand the tweet, or lean on these
platform conventions? It's realistic: cross-posted text loses the check-in, other platforms don't use hashtags.

**Did:** `p3/stress_build.py` → 5 copies of the 2k test subset, paired row by row with the originals:
no "@ Place" (1,031 tweets changed, 36 become empty), `#` removed but words kept (879 changed: format only, a control),
hashtags removed (879), both removed (1,548 changed, 75 empty), and typos in ~10% of words (1,035 changed: noise that
removes no information on purpose, a second control). Scored like 4b: F1 change, consistency (all tweets and changed
tweets only), and the F1 change of the cue emojis 📷 📸 🎄 🇺🇸. *(fill in from results/step4bc/report.md)*

**What to look for:** if a model drops a lot on "no hashtags" but not on "`#` removed, words kept", it used the topic
words, not the `#` format; a drop concentrated on 📷/📸 under "no '@ Place'" means it learned the check-in shortcut. P1
(bag of words) should be hit hardest by typos (unknown tokens); the LLMs' subword tokens should cope better.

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
- **Step 1 (prompting):** same as step 2 with https://colab.research.google.com/github/Anaelena8/NLP-project-3/blob/main/colab/step1_prompting.ipynb → *Run all*. Downloads `step1_results.zip`: unzip into `results/step1/` and commit.
- **Steps 4b + 4c:** `colab/step4bc_robustness.ipynb` → *Run all* (after step 1). Downloads `step4bc_results.zip`: unzip at the repo root and commit. P1/P2 on the same sets (laptop): `../nlp1-project2/.venv/bin/python p3/ood_baselines.py --sets "stress_*.jsonl" "para_*.jsonl" --out results/step4bc`, then `python p3/robustness_report.py --pred_dirs results/step4bc`.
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

- `common.macro_f1` averaged over every label in gold or predictions, so an unparseable answer (−1) became a 21st class with F1 = 0 and lowered every generation score. Fixed in the step-1 PR (scoring results never had −1, so they are unchanged).
- `common.parse_letter` reads only the first character ("I think it's (E)" → I); step 1 uses a stricter parser (`p3/prompting/labels.py`).
- 4b's paraphrases come from one model (Qwen2.5-3B), not checked against a second paraphraser *(unless we do it)*.

## 8. Oral exam: likely questions

Fill in the short answers once the results are in. Each of us should be able to answer **all** of these.

| Question | Short answer |
|---|---|
| Which LLM and why? | Qwen2.5-0.5B-Instruct: the course model, fits a free T4 for both prompting and LoRA, and using the same model for both makes the comparison about the adaptation method only. *(+ step-1 `models` result)* |
| How did you turn classification into a prompt? Why that way? | Multiple choice A–T with emoji + name per option; predict the most likely of the 20 letter tokens (scoring): no invalid answers, no sampling, one forward pass. Compared with generating + parsing and with emoji/name answers in step 1. *(numbers)* |
| What did the instruction / examples / sampling change? | *(fill in from results/step1/step1_summary.md; compare each effect with the seed spread)* |
| What is LoRA, intuitively? Why does it save memory? | |
| What does the LoRA rank do? What did you pick and why? | |
| What did fine-tuning cost vs. prompting, and was it worth it? | |
| How did you handle experimental uncertainty? | |
| Is the LLM better than P1 / P2? By how much, at what cost? | |
| Where did the OOD data come from? How good is it? | |
| How did you make the paraphrases? Did you check them? | Qwen2.5-3B-Instruct, 3 sampled rewrites of 400 test tweets (20 per emoji). Automatic: embedding similarity, words kept, length, emoji leak → filter. By hand: 60 pairs (meaning kept, emoji still fits, fluent). *(kept %, hand-check %)* |
| Which models were most / least consistent across paraphrases? | *(fill in: consistency column of results/step4bc/report.md)* |
| Why that stress test? What did it show? | Surface cues: half the tweets end in "@ Place", 44% have hashtags, and P2 showed the check-in is a 📷/📸 shortcut. Removing them tests understanding vs. shortcuts; `#`-only removal and typos are controls. *(fill in)* |
| What would you do to make the models more robust? Why should it work? | |
| What do LLMs do here that P1/P2 couldn't? | |

## 9. AI-use log (add to the write-up)

| What | Tool | What we checked / changed ourselves |
|---|---|---|
| This guide (plan + split) | Claude Code | *(fill in)* |
| Step 1 code (`p3/prompting/`), 4b/4c code, notebooks, tests, draft answers in this guide | Claude Code | *(Pravallika: what you checked/changed, e.g. read the prompts, checked raw outputs, filled the hand-check sheet)* |
| *(fill in)* | | |
