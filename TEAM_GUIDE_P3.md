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
| 0 | Shared setup (section 3): model, test subset, label format, `predict()` + `evaluate()` | **together** | ⏳ |
| 1 | 0-shot and few-shot prompting: instruction, number/order/choice of examples, sampling parameters, optionally a 2nd model family | Pravallika | ⏳ |
| 2 | LoRA fine-tuning: why LoRA, hyperparameters, resource cost vs. F1 | **us** | ⏳ |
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

## 3. Shared setup: agree on this before anyone starts

| Decision | What to fix | Our choice |
|---|---|---|
| Base LLM | Same instruct model for prompting **and** as the LoRA base, so the comparison is clean. Tutorial-sized (it must fit our GPU budget). Write down *why* (oral question for step 1). | *(fill in)* |
| Test subset | LLM inference on the full test set is slow. One **stratified** subset (e.g. ~2k tweets, fixed seed), used by everyone, saved as a file. | *(fill in: size, seed, path)* |
| Dev data | Subset of the validation set for choosing prompts / hyperparameters. **Never tune on the test subset.** | *(fill in)* |
| Label format | How the 20 emojis are shown to the model (the emoji itself? a name? a letter A–T?) and how the answer is parsed. What happens when the output is unparseable (count it as wrong, and log how often it happens). | *(fill in)* |
| `predict(texts) -> labels` | One function per system, same signature, so the step-4 tests can run any model. | *(fill in: file)* |
| `evaluate(gold, pred)` | Macro-F1 + bootstrap 95% CI over the test subset, plus accuracy. Same code for every number we report. | *(fill in: file)* |
| Predictions file | Same CSV format as P1/P2 `test_preds` (one row per tweet: id, gold, pred), one file per system × condition. | *(fill in: folder)* |
| Resource log | For every run: GPU type, wall-clock time, peak memory, number of trainable parameters. Needed for step 3. | *(fill in: where we log it)* |
| Seeds | Few-shot example choice and LoRA training: ≥ 3 seeds for the main settings, so we can report variance. | *(fill in)* |

---

## 4. Which file does what (our code)

*(fill in as files are created)*

| File | What it does | Owner |
|---|---|---|
| | shared `predict` / `evaluate` / data loading | together |
| | prompting experiments (step 1) | Pravallika |
| | LoRA training + sweep (step 2) | us |
| | domain-shift data + eval (4a) | us |
| | paraphrase generation + eval (4b) | Pravallika |
| | stress test (4c) | Pravallika |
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

*(fill in once the code exists: environment, data download, one command per step, expected run time)*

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
