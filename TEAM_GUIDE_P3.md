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
| 1 | 0-shot and few-shot prompting: instruction, number/order/choice of examples, sampling parameters, optionally a 2nd model family | Pravallika | ✅ results in `results/step1/` (not run: emoji/name answer formats, optional 2nd model family) |
| 2 | LoRA fine-tuning: why LoRA, hyperparameters, resource cost vs. F1 | **us** | ✅ |
| 3 | Comparisons: one results table + figures (P1, P2, prompting, LoRA) with uncertainty and resource cost | **us** (Pravallika sends her numbers in the shared format) | ✅ incl. prompting (`results/step3/table.md`) |
| 4a | Domain shift: find or build out-of-domain data, run all models | **us** | ✅ incl. the best prompt |
| 4b | Paraphrase robustness: build paraphrases, check their quality, run all models | Pravallika | ✅ base, best prompt, LoRA, P1, P2 (`results/step4bc/`); the 60-pair hand check to fill in |
| 4c | Our own stress test (e.g. typos, strip hashtags/mentions, adversarial words) | Pravallika | ✅ base, best prompt, LoRA, P1, P2 (`results/step4bc/`) |
| 5 | Ideas to improve robustness + rationale for one | **together** | ✅ draft by Pravallika (selective prediction, evidence in `results/step5/`); Ana-Elena: read and agree |
| ★ | Extra mile (optional): test one idea from 5 (e.g. chain-of-thought, selective prediction) | whoever has time | — skipped (optional) |
| | Write-up / slides | both, each for own parts | ✅ full deck `slides/slides_P3.html` / `.pdf`, 6 slides (3 each) |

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
| `colab/step2_lora.ipynb` | Runs steps 2 and 4a (LLM part) on a free Colab T4: base 0-shot, 4-setting sweep, best × 3 seeds, best on 45k, OOD scoring | us |
| `p3/ood_build.py` | Builds the OOD sets `data/ood_instagram.jsonl`, `data/ood_youtube.jsonl` (4a) | us |
| `p3/ood.py` | Scores base model + LoRA adapters on the OOD sets (Colab) | us |
| `p3/ood_baselines.py` | Retrains P1 (BoW) and P2 (GRU, 3 seeds) on the full train set, scores test subset + OOD sets (laptop CPU, ~6 min) | us |
| `p3/paraphrase_build.py` | 4b: 400 test tweets (20 per emoji) × 3 LLM paraphrases, automatic quality filter, 60-pair hand-check sheet → `data/para_test.jsonl`, `data/para_handcheck.csv` | Pravallika |
| `p3/stress_build.py`, `data/stress_*.jsonl` | 4c: the 2k test tweets without the "@ Place" check-in / without hashtags / without the `#` only / without both / with typos | Pravallika |
| `p3/robustness.py` | 4b + 4c: scores base 0-shot, best prompt and LoRA on the original, paraphrased and perturbed tweets | Pravallika |
| `p3/robustness_report.py` | 4b + 4c: F1 change (paired bootstrap), prediction consistency, cue-emoji F1, figure → `results/step4bc/` | Pravallika |
| `colab/step4bc_robustness.ipynb` | Runs 4b + 4c on a Colab T4 (after step 1) | Pravallika |
| `p3/ood_baselines.py --sets ... --out ...` | P1/P2 on any data/*.jsonl set (added `--sets`/`--out` for 4b/4c) | us |
| `p3/compare.py` | Step 3: table, paired bootstrap, figures → `results/step3/`; picks up every `results/*/preds/*.npz` (put step 1 results in `results/step1/`) | us |
| `p3/selective.py` | Step 5 evidence from saved predictions (no GPU): abstain below a confidence threshold, flips by confidence, paraphrase vote → `results/step5/` | Pravallika |
| `slides/slides_1-4bc-5.html` → `.pdf` | Pravallika's 3 slides (1 prompting, 4b + 4c robustness, 5), same design; figures from `p3/make_slide_figs_p.py` | Pravallika |
| `slides/slides_P3.html` → `.pdf` | The full deck, 6 slides: 1, 2, 3, 4a, 4b + 4c, 5 (`python slides/build_deck.py` from both slide files) | both |
| `slides/slides_2-4a.html` → `.pdf` | Our slides (2 LoRA, 3 comparison, 4a domain shift) in the P2 slide design; figures from `p3/make_slide_figs.py` + `p3/compare.py`. Re-print: Chrome `--headless --print-to-pdf` (command at the top of the HTML) | us |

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

**Did:** `p3/prompting/` + `colab/step1_prompting.ipynb` (design and reasons: `docs/step1_prompting.md`). Start = the
shared setup (`base_0shot`). Experiments on the 1k dev subset, each changing one thing and carrying the winner forward.
Full tables + figures: `results/step1/step1_summary.md`. Dev macro-F1 (points; ± = sd over 3 seeds where the seed matters):

| Experiment (dev) | Settings → macro-F1 | Kept |
|---|---|---|
| framing (0-shot) | score letters 1.3 · generate letters 1.2 (8.8% unparseable) · emoji / name as answers: not run (out of memory on the T4; fixed too late to rerun) | score letters (shared, = LoRA's format) |
| instruction (0-shot) | tutorial 1.3 · **minimal 2.5** · task 0.7 · detailed 1.8 | minimal |
| k (balanced demos, inline) | 0: 2.5 · 1: 2.1 ± 0.5 · 5: 1.4 ± 0.3 · 10: 2.0 ± 0.3 · 20: 2.4 ± 0.7 · **40: 2.8 ± 0.1** | 40 |
| choice (k = 40) | random 2.1 ± 0.6 · balanced 2.8 ± 0.1 · **similar (TF-IDF) 12.3 ± 3.1** | similar |
| order | random 12.3 ± 3.1 · grouped by emoji 8.6 ± 0.9 · **most similar last 14.1** | most similar last |
| style | inline in the system prompt 14.1 · **chat turns 20.1** | chat |
| sampling (generate instead of score) | greedy 18.7 · T 0.3: 15.8 ± 0.8 · T 0.7: 12.2 ± 0.4 · T 1.0: 10.0 ± 0.2 (6% unparseable) · T 1.5: 4.6 ± 0.5 (50% unparseable) · T 1 + top-p 0.9: 10.6 ± 0.7 · 5 samples T 0.7 + vote: 12.9 | scoring (20.1) |
| other models | not run (optional; time) | – |

Final setting `prompt_best`: Qwen 0.5B, minimal instruction, the 40 most similar training tweets as chat turns (most
similar last), letters scored. It is deterministic (the seed picks nothing), so one run. **Test 11.4 [10.1, 12.8]**,
Instagram 8.2, YouTube 8.5 (`results/step3/table.md`). 147 s per 1k tweets on a T4 (1,552 prompt tokens per tweet) vs.
16 s for 0-shot and 23 s for LoRA.

**Answers:**
- *LLM:* Qwen2.5-0.5B-Instruct: the course model and our LoRA base, so prompting vs. LoRA compares two ways of adapting
  one model; small enough to try ~70 prompt settings on a free T4. A second model family of similar size (the notebook's optional
  extension) was not run, for time; the code supports it (`models` experiment in `p3/prompting/sweep.py`).
- *Framing:* multiple choice A–T, answered by scoring the 20 letters: never unparseable, no sampling, one forward pass.
  Generating and parsing the same prompt gives about the same 0-shot score (1.2 vs. 1.3) but 8.8% unusable answers.
  With the best prompt, greedy generation still loses 1.4 points to scoring (18.7 vs. 20.1).
- *Instruction:* barely matters at 0-shot: all four wordings stay near chance (0.7–2.5; always-❤ = 1.8). The 0.5B model
  mostly answers the same letter whatever the wording.
- *Number of examples:* balanced random examples don't help at any k (1.4–2.8 for k = 1–40, within the seed spread).
- *Choice:* the big effect. Retrieving the 40 most similar training tweets: 2.8 → 12.3 (seed sd 3.1 for random order).
  The model mostly copies the emoji of near-identical tweets rather than learning the task from examples.
- *Order:* matters once the examples are relevant: most similar last 14.1 > random 12.3 ± 3.1 > grouped by emoji 8.6
  (grouping puts a block of one emoji right before the question). *Style:* examples as chat turns instead of one long
  system prompt: 14.1 → 20.1, the biggest single gain after choice.
- *Sampling:* hurts monotonically with temperature (greedy 18.7 → T 1.5: 4.6, half the answers unparseable); a 5-sample
  vote (12.9) recovers little. For a one-token answer, scoring the options is strictly better than sampling.
- *Dev overestimates test (20.1 → 11.4).* Part winner's curse (best of ~70 settings), part leakage: 4.4% of dev tweets
  are exact copies of training tweets and 5.3% near-copies (TF-IDF similarity > 0.9), vs. 0.1% / 0.9% in test.
  Retrieval finds them and copies their emoji: 75% correct on those 53 dev tweets. Without them the best prompt scores
  15.1 on dev. Lesson: when prompting by retrieval, deduplicate the dev set against the retrieval pool.
- *vs. the others (test):* best prompt +10.1 over 0-shot [+8.8, +11.5]; tied with LoRA on 10k tweets (LoRA +0.9
  [−0.7, +2.3]); far behind LoRA on 45k (−11.7) and below P1 (19.2) and P2 (21.6). No training, but 9× the inference cost of 0-shot.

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

**Did:** (`p3/compare.py` → `results/step3/table.md`, `compare.json`, `fig_f1_conditions.png`, `fig_cost.png`)

- **Same tweets for everyone:** all systems scored on the same 2k test subset (and the same OOD sets).
  P1 and P2 were retrained once on the full training set with their final settings (`p3/ood_baselines.py`; no models
  had been saved). Check: on our subset they score as before (P1 19.2 vs. 19.4 for P1's 15-model vote, P2 21.6 vs. 23.5
  for P2's 5-fold ensemble; single models are a little weaker than ensembles).
- **Uncertainty, two ways:** spread over 3 training seeds (± = sd), and a 95% bootstrap CI over tweets. System A vs. B:
  **paired** bootstrap on the same tweets (difference, its CI, P(A better)).

| System | Test macro-F1 | 95% CI | Accuracy | Trainable params | Training | Inference |
|---|---|---|---|---|---|---|
| P1 bag-of-words + bigrams | 19.2 | [17.3, 20.9] | 25.9 | – (logistic regression) | 0.2 min, laptop CPU | fast on CPU (not timed) |
| P2 GRU, GloVe (3 seeds) | 21.6 ± 0.6 | [20.2, 23.7] | 23.3 | – | 1.7 min, laptop CPU | fast on CPU (not timed) |
| Qwen 0.5B, 0-shot | 1.3 | [0.9, 1.7] | 2.6 | 0 | – | 16 s / 1k tweets, T4 |
| Qwen + LoRA, 10k tweets (3 seeds) | 11.9 ± 1.5 | [11.0, 13.4] | 28.6 | 8.8M | 9.2 min, T4 | 23 s / 1k tweets, T4 |
| **Qwen + LoRA, 45k tweets** | **23.1** | [21.4, 24.7] | **37.6** | 8.8M | 41 min, T4 | 23 s / 1k tweets, T4 |
| Qwen 0.5B, best prompt (step 1) | 11.4 | [10.1, 12.8] | 23.3 | 0 | – (no training) | 147 s / 1k tweets, T4 |

Paired differences (macro-F1 points, test): LoRA-45k − P2 GRU **+1.0 [−1.0, +3.0]**, P(better) 0.85;
LoRA-45k − P1 **+3.9 [+1.8, +5.9]**; P2 − P1 +2.9 [+0.6, +5.1]; LoRA-10k − 0-shot +11.0 [+9.7, +12.2].

**Answers:**
- **LLM vs. P1/P2 in domain:** fine-tuned Qwen beats P1 clearly and **ties** P2 on macro-F1 (the CI of the
  difference includes 0). It is much more accurate (37.6% vs. 23–26%): it gets the frequent emojis right more often,
  while P2's class-weighted loss trades accuracy for rare emojis.
- **0-shot is useless here** (1.3, below the ~5 of random guessing): a 0.5B model can't use a 20-option list; it
  mostly answers the last letters (T, R, S, O), a position bias. Pravallika's step 1 will show whether better prompts
  or examples fix that.
- **Cost:** ~25× the training time of the GRU on much stronger hardware (T4 GPU vs. laptop CPU), a 1 GB model, and
  ~23 s per 1k tweets on a GPU at inference vs. a fraction of a second on CPU for P1/P2 (not timed precisely). For a tie on tweets, that's hard to justify on F1 alone, which is
  why step 4 matters.
- **Display:** one dot plot with all systems × conditions (CIs on test) and one F1-vs-cost plot; the table has the
  rest.

### Step 4: what do LLMs do that P1/P2 can't?

#### 4a. Domain shift (us)

**Asked:** how did you get out-of-domain data (or construct it)? Motivate the choice, be critical about its quality. What did you observe?

**Data** (`p3/ood_build.py` → `data/ood_instagram.jsonl`, `data/ood_youtube.jsonl`, 500 posts each):
- **Same labelling as TweetEval:** keep a post only if its **only** emoji is one of our 20 (repeats allowed), remove
  the emoji, it becomes the label. Posts with any other emoji, skin tones or combined emojis are dropped; ≥ 3 words left.
- **Instagram captions** (`prakhars/instagram_captions`, 14k captions → 500): a *near* shift. Other platform, captions
  under photos (food, fashion, travel, celebrities), longer (median 15 words) and with more hashtags. Labels spread
  over all 20 emojis (❤ 18%, 😍 18%, ✨ 11%).
- **YouTube comments** (`AmaanP314/youtube-comment-sentiment`, first 209k comments of 1M → 500): a *far* shift.
  Replies to videos (sports, tech, music, news), short (median 10 words), some not in English. Labels very skewed:
  😂 52%, ❤ 29%; 📷, ☀, 🎄, 📸 never occur.
- **Quality, honestly:** distant labels are noisy (the emoji the author chose, not "the right" one), same as TweetEval
  itself. We read samples: labels look plausible, no leftover emoji, but YouTube has some non-English comments and the
  first 209k comments come from a limited set of videos. With 500 posts, rare emojis have only a few examples, so OOD
  scores have wide CIs (±4 points), and YouTube macro-F1 is driven by 😂/❤. Report accuracy next to F1.

**Results** (macro-F1; drop from test in brackets):

| System | Test | Instagram | YouTube | Relative drop Insta / YT |
|---|---|---|---|---|
| P1 bag-of-words | 19.2 | 13.2 (−6.0) | 8.5 (−10.6) | −31% / −55% |
| P2 GRU (3 seeds) | 21.6 | 12.3 ± 2.1 (−9.2) | 4.9 ± 0.3 (−16.6) | −43% / −77% |
| Qwen 0-shot | 1.3 | 1.5 | 1.5 | – |
| Qwen best prompt (step 1) | 11.4 | 8.2 (−3.2) | 8.5 (−2.9) | −28% / −25% |
| Qwen + LoRA 10k (3 seeds) | 11.9 | 7.7 ± 2.0 (−4.2) | 9.9 ± 0.9 (−2.0) | −35% / −17% |
| **Qwen + LoRA 45k** | **23.1** | **14.7** (−8.4) | **14.5** (−8.6) | **−36% / −37%** |

Paired, LoRA-45k vs. P2 GRU: Instagram +0.1 [−3.7, +4.0] (tie), **YouTube +9.6 [+6.7, +15.4]**; vs. P1: Instagram
+1.5 [−3.1, +6.4] (tie), **YouTube +5.9 [+2.7, +11.7]**. Accuracy on YouTube: LoRA 62.6%, P1 43.6%, GRU 29.2%
(always answering 😂 would give 52%).

**Answers:**
- **Every system drops a lot out of domain.** Emoji use is platform-specific, so some drop is expected, not a bug.
- **Near shift (Instagram): no real difference** between LoRA, P1 and P2 (all ~12–15, CIs overlap).
- **Far shift (YouTube): the LLM holds up much better.** Its drop is the same on both sets (~8.5 points, −37%),
  while P2 collapses (−77%, below P1). GRU + GloVe Twitter learned tweet-specific patterns; Qwen's pretraining on
  varied web text (comments, forums, other languages) carries over. **This is the "something earlier approaches can't
  do" for step 4:** similar in domain, more robust far from it.
- **Caveat:** part of YouTube's accuracy gap comes from LoRA predicting ❤/😂 often, which matches YouTube's skew; but
  macro-F1 (which punishes that) shows the same ranking, so it's not only the prior.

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
Full tables: `results/step4bc/report.md`. LoRA here = the final step-2 setting **retrained in Pravallika's Colab**
(same command and seeds; Ana-Elena's adapters weren't shared): test-subset F1 12.2 / 13.2 / 9.9 vs. her 12.3 / 13.2 / 10.3.
P1/P2: retrained on the full training set with their final settings (`p3/ood_baselines.py --sets ...`, Pravallika's Mac CPU), as in 4a.
The best prompt (`prompt_best`, deterministic, 1 run) was scored in a second Colab run.

- **Quality:** 977 of 1,200 paraphrases kept (81%). Median similarity 0.83, median share of original words kept 0.53
  (so real rewording), length ratio 1.07. Flags: 26 added an emoji (stripped), 6 identical, 2 refusals.
  Hand check: *(fill in from data/para_handcheck.csv)*.
- **Results (kept paraphrases, 400 tweets):**

| System | F1 orig | F1 paraphrased | Δ | Consistency | All paraphrases agree |
|---|---|---|---|---|---|
| P1 bag-of-words | 18.8 | 14.5 | **−4.3** [−6.8, −1.9] | 37% | 19% |
| P2 GRU (3 seeds) | 23.9 | 20.1 | **−3.8 ± 0.5** | 49% ± 2 | 31% ± 2 |
| Qwen 0-shot | 2.2 | 2.2 | +0.0 | 51% | 33% |
| Qwen + LoRA 10k (3 seeds) | 10.1 | 10.2 | +0.1 ± 1.2 | 82% ± 3 | 71% ± 5 |
| Qwen best prompt (step 1) | 9.2 | 10.4 | +1.3 [−0.5, +3.1] | 49% | 30% |

- **Reading:** rewording is where the LLM clearly beats P1/P2. P1 and P2 lose ~4 points and keep only 37% / 49% of
  their answers: they match words (BPE tokens, GloVe vectors), and a paraphrase changes the words. LoRA keeps 82% and
  its F1 doesn't move: pretraining taught it that different words can mean the same thing. (P2 F1 on the 400-tweet
  originals is higher than LoRA 10k's; the comparison is about the *change*, each system against itself.)
- LoRA is not immune: about 1 in 5 of its predictions changes when the tweet is reworded
  with the same meaning, and for 29% of tweets the paraphrases don't all get the same emoji. The same F1 hides
  different individual answers: errors swap places rather than grow. The 0-shot model flips half its answers (it is
  near chance, so its answers are close to noise anyway).
- **The best prompt is as unstable as P2** (49% unchanged, 30% all agree), even though its F1 doesn't drop (+1.3, CI
  [−0.5, +3.1]). Same model as LoRA, so this is not about the model: the 40 examples in its prompt are the most similar
  training tweets by TF-IDF *word overlap*, so a reworded tweet retrieves different examples, and the model mostly
  copies their emoji (step 1). Prompting by retrieval inherits the bag-of-words weakness of its retriever; LoRA puts the
  task into the weights and is far more stable. A sentence-embedding retriever would be the obvious fix to try.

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
tweets only), and the F1 change of the cue emojis 📷 📸 🎄 🇺🇸. Same systems as 4b (LoRA retrained, 3 seeds; P1;
P2, 3 seeds; best prompt). Full tables per condition: `results/step4bc/report.md`.

| Condition (2k test tweets) | Tweets changed | LoRA 10k: Δ F1 | LoRA: consistency on changed tweets | LoRA: Δ F1 📷 📸 🎄 🇺🇸 |
|---|---|---|---|---|
| no "@ Place" | 52% | −0.3 ± 0.3 | 88% ± 5 | −3 +1 +2 −2 |
| `#` removed, words kept | 44% | −0.1 ± 0.1 | 89% ± 3 | −2 −0 +0 +0 |
| no hashtags | 44% | −0.5 ± 0.2 | 81% ± 4 | +0 +0 +1 −4 |
| no "@ Place", no hashtags | 77% | −0.9 ± 0.5 (seed 0 CI [−1.9, −0.1]) | 80% ± 6 | −3 −0 +3 −7 |
| typos (10% of words) | 52% | −0.2 ± 0.1 | 91% ± 3 | −1 +0 −1 −0 |

**Reading:** LoRA (10k) leans on the cues only a little: removing both costs under 1 point overall, with the clearest
loss on 🇺🇸 (−7, hashtags like #usa / #4thofjuly) and 📷 (−3, the check-in). Removing only the `#` changes almost
nothing, so it uses the hashtag *words*, not the format. Typos barely matter (subword tokens cope). Still, 1 in 5
changed tweets gets a different prediction. The 0-shot model is near chance, so its changes are noise.

**P1 and P2 on the same conditions:**

| Condition | P1: Δ F1 | P1: consistency on changed | P2 GRU: Δ F1 | P2: consistency on changed | Δ F1 🇺🇸: P1 / P2 / LoRA |
|---|---|---|---|---|---|
| no "@ Place" | +0.2 | 62% | −0.1 ± 0.6 | 62% ± 2 | +1 / +0 / −2 |
| `#` removed, words kept | +0.1 | 67% | −0.6 ± 0.3 | 83% ± 2 | +1 / +2 / +0 |
| no hashtags | −0.3 | 58% | −1.3 ± 0.6 | 64% ± 3 | **−11 / −5 / −4** |
| no "@ Place", no hashtags | −0.1 | 56% | −1.5 ± 0.3 | 57% ± 3 | **−13 / −6 / −7** |
| typos (10% of words) | +0.1 | 69% | −0.6 ± 0.3 | 78% ± 2 | −1 / −3 / −0 |

**Reading, all systems:** nobody depends heavily on the cues: every overall drop is under 2 points. P2 loses the most
once hashtags go (−1.5); 🇺🇸 is the clearest hashtag emoji for all three (P1 −13). The check-in matters less than P2's
error analysis suggested (📷 −2 to −3). The big difference is stability: on the tweets we touched, LoRA keeps 80–91% of
its answers, P1/P2 only 56–83%. Typos: P1's F1 doesn't move (its BPE vocabulary splits a misspelled word into known
pieces), but 31% of its answers on touched tweets change; LoRA 9%.

**Best prompt (`prompt_best`, 1 run):** F1 doesn't drop on any condition (+0.1 to +0.6, all CIs include 0), but it
changes many answers: 59% unchanged on the tweets touched by "no cues", 70% "no hashtags", 60% "no '@ Place'", 73%
typos (only "`#` removed" leaves it at 90%). Same reason as in 4b: different words → different retrieved examples.

**What to look for:** if a model drops a lot on "no hashtags" but not on "`#` removed, words kept", it used the topic
words, not the `#` format; a drop concentrated on 📷/📸 under "no '@ Place'" means it learned the check-in shortcut. We
expected P1 to be hit hardest by typos; its F1 held (BPE), but its answers moved most.

### Step 5: ideas to improve (together)

**Asked:** ideas (other than collecting training data for the specific attack) to improve performance, or at least to
avoid leading users into errors. For one, a short but convincing rationale.

**Candidates:** abstain when the model isn't confident (selective prediction); ensemble over paraphrases/prompts and
take the majority vote; train LoRA with augmented (noisy / paraphrased) inputs; chain-of-thought prompting.

**Ideas** (the brief rules out "collect training data for the attack"):
1. **Abstain or show the top 3 when the model isn't confident** (selective prediction). Cheap: the 20 probabilities
   are already there.
2. **Vote over paraphrases or prompts** (test-time augmentation): predict on several rewordings and average. Targets
   the 18% flips of 4b directly, but costs one extra model call per rewording.
3. **Train LoRA on noisy / paraphrased / cue-stripped copies of the training tweets** (augmentation): teaches the model
   that rewording and missing hashtags or check-ins shouldn't change the emoji. Needs a retrain (41 min for 45k).
4. **Calibrate** (temperature scaling on dev) so the confidence means what it says; makes idea 1 easier to set.
5. **Larger model / chain-of-thought prompting:** more robust reasoning, but much more compute, and a 0.5B model
   reasons poorly.

**Our pick: selective prediction (idea 1).** Every result above points the same way: the systems are wrong more than
they're right (best accuracy 38%), and robustness fails are spread thinly (macro-F1 barely moves under paraphrase or cue
removal) while individual answers flip. We can't make a 0.5B model much smarter cheaply, but we can stop it from
*leading users into errors*, which the brief names as an acceptable goal. It needs no retraining and no extra calls.

**Evidence, from saved predictions** (`p3/selective.py` → `results/step5/selective.md`, `fig_selective.png`):

| Qwen + LoRA 45k, abstain on the 20% least confident **dev** tweets | Answered | Accuracy: all → answered (on the abstained tweets) | Macro-F1: all → answered |
|---|---|---|---|
| test | 76% | 37.6 → **43.2** (19.9) | 23.1 → 24.7 |
| Instagram | 73% | 26.4 → **28.6** (20.6) | 14.7 → 16.2 |
| YouTube | 86% | 62.6 → **67.1** (35.2) | 14.5 → 13.4 |

| LoRA 10k (3 seeds): confidence on the original, lowest → highest quarter | Prediction flips | Accuracy |
|---|---|---|
| paraphrased (4b) | 34% → 17% → 13% → 5% | 6% → 6% → 13% → 41% |
| hashtags + check-in removed (4c) | 39% → 22% → 13% → 10% | 15% → 21% → 30% → 48% |
| typos (4c) | 22% → 8% → 4% → 2% | 14% → 21% → 31% → 47% |

**Rationale:**
- **Low confidence marks the risky answers.** The least confident quarter is almost always wrong (6–15%) *and*
  unstable: it flips 4–11× more often than the most confident quarter. So the 4b/4c fragility is
  concentrated where the model already "knows" it is unsure.
- **The threshold carries over.** Set on dev, it still answers 73–86% of out-of-domain posts and still raises accuracy
  there; the abstained tweets are the bad ones everywhere (20–35% accurate vs. 29–67% answered).
- **Top-3 as the softer version:** LoRA's top 3 contain the right emoji for 64% of test tweets (vs. 38% for the top 1),
  82% on YouTube. An emoji suggester that offers three options when unsure is useful even when the top 1 is wrong.
- **What we tried that didn't work:** averaging LoRA's probabilities over the original + its paraphrases (idea 2):
  macro-F1 10.3 → 10.4 (± 2), accuracy unchanged, for 3–4× the compute. Voting removes flips, not errors.
- **Limits:** abstaining doesn't make the model more accurate on the tweets it must answer, and it abstains more on
  rare emojis (YouTube macro-F1 on answered tweets drops 14.5 → 13.4: it gives up on rare classes). The threshold
  should be set per use case (how costly is a wrong suggestion vs. none). P1/P2 and the best prompt gain similarly,
  but they have no dev predictions, so their threshold had to come from test (optimistic; in `selective.md` only).

### Extra mile (optional)

Skipped (optional; we decided not to do it). The numbers in step 5 come from predictions we already had and only back
up the rationale; we did not build or train anything new for it.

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

- **Laptop vs. GPU:** the first LoRA test on the M4 made the laptop unusable (and the 1 GB model download was very
  slow), so all LLM work moved to a free Colab T4. P1/P2 retraining stayed on the laptop CPU (2 threads, low priority).
- **Undertrained first LoRA runs:** the sweep used 10k tweets × 1 epoch to fit the time; all settings mostly predicted ❤.
  One extra run on all 45k tweets doubled macro-F1. So the sweep compares settings in a low-data regime; the
  rank/placement conclusions might differ with full data (no time to re-sweep). The 45k run has only 1 seed.
- **Not tuned:** learning rate, epochs, class-weighted loss. P2 used class weights; LoRA didn't, which partly explains
  its higher accuracy / lower rare-emoji F1.
- **A metric bug we caught:** macro-F1 first averaged over all 20 emojis even when an emoji was absent from both gold
  and predictions (counted as F1 = 0). Irrelevant on dev/test (all 20 occur), but it would have unfairly lowered
  YouTube scores. Fixed before computing OOD numbers (`common.macro_f1`).
- **Colab hiccups:** a package upgrade broke `datasets` (fixed: install only `peft`), Drive mount failed once
  (re-run the cell, tick all permissions), and the browser blocked a second automatic download.
- **P1/P2 numbers differ slightly from Projects 1/2:** single retrained models vs. the ensembles we reported then.

- `common.macro_f1` averaged over every label in gold or predictions, so an unparseable answer (−1) became a 21st class with F1 = 0 and lowered every generation score. Fixed in the step-1 PR (scoring results never had −1, so they are unchanged).
- Step 1's emoji/name scoring ran out of GPU memory on the T4 (log-softmax over the whole sequence × 150k vocabulary);
  fixed, but those 4 framing runs are still to be redone.
- The dev subset shares exact / near-duplicate tweets with the training set (4.4% / 5.3%, test: 0.1% / 0.9%). It barely
  matters for LoRA, but retrieval-based prompting copies their labels, so step 1's dev score (20.1) overstates test (11.4).
- `common.parse_letter` reads only the first character ("I think it's (E)" → I); step 1 uses a stricter parser (`p3/prompting/labels.py`).
- 4b's paraphrases come from one model (Qwen2.5-3B), not checked against a second paraphraser.
- The LoRA adapters lived on Ana-Elena's Drive, so for 4b/4c Pravallika retrained the 10k setting in her own Colab
  (same command, seeds 0–2). It reproduced: 12.2 / 13.2 / 9.9 vs. 12.3 / 13.2 / 10.3 on the test subset. The 45k model
  was not retrained (41 min), so 4b/4c use the 10k LoRA, not the best one.
- The first 4b/4c Colab run skipped the best prompt: it looked for `step1_best.json` on Drive, which wasn't there.
  Fixed (falls back to `results/step1/step1_best.json` in the repo) and rerun (Drive failed to mount that time, so
  results stayed in the Colab session and came back as a zip).
- Step 1 left out the emoji/name framing reruns and a second model family (time).
- The hand-check sheet first lost its line endings when the patch was applied (CRLF); fixed by writing it with `\n`.

## 8. Oral exam: likely questions

Fill in the short answers once the results are in. Each of us should be able to answer **all** of these.

| Question | Short answer |
|---|---|
| Which LLM and why? | Qwen2.5-0.5B-Instruct: the course model, fits a free T4 for both prompting and LoRA, and using the same model for both makes the comparison about the adaptation method only. (We didn't get to a second model family.) |
| How did you turn classification into a prompt? Why that way? | Multiple choice A–T with emoji + name per option; predict the most likely of the 20 letter tokens (scoring): no invalid answers, no sampling, one forward pass, and the same format LoRA is trained on. Generating + parsing the same prompt: 8.8% unusable answers at 0-shot, and 1.4 points lower than scoring with the best prompt. |
| What did the instruction / examples / sampling change? | Instruction: ~nothing (all near chance). Balanced random examples: nothing at any k. *Similar* examples: 2.8 → 12.3; most similar last 14.1; as chat turns 20.1 (dev). Sampling only hurts (greedy 18.7 → T 1.5: 4.6). Dev 20.1 is inflated by near-duplicates of train tweets in dev; test 11.4. |
| What is LoRA, intuitively? Why does it save memory? | Freeze the model; for chosen weight matrices learn a small update W + B·A of rank r. Only A and B (8.8M of 494M numbers, 1.8%) get gradients and Adam states, so it fits a 16 GB T4 and adapters are a few MB. |
| What does the LoRA rank do? What did you pick and why? | Rank = width of the update = capacity. Rank 4 → 16 alone changed nothing; rank 16 on attention **and** MLP was best on dev (11.2 vs ~5). Picked that; then more data (45k) mattered far more than rank. |
| What did fine-tuning cost vs. prompting, and was it worth it? | 41 min T4 training, 8.8M parameters, 10 GB GPU memory; 0-shot costs nothing but scores 1.3. LoRA: 23.1. The best prompt needs no training and reaches 11.4 (= LoRA on 10k), but costs 147 s per 1k tweets (40 examples in every prompt), 6× LoRA's inference. Worth it only if you can't train. |
| How did you handle experimental uncertainty? | 3 seeds (sd), 95% bootstrap CIs over tweets, paired bootstrap for A vs. B on the same tweets; tuning only on dev, test used once. |
| Is the LLM better than P1 / P2? By how much, at what cost? | Better than P1 (+3.9), tied with P2 GRU (+1.0, CI [−1.0, +3.0]) on tweets, much higher accuracy (37.6 vs 23%). Costs ~25× the training time, on a GPU, and much slower inference (23 s per 1k tweets on a T4). |
| Where did the OOD data come from? How good is it? | Instagram captions (near shift) and YouTube comments (far shift), labelled like TweetEval (single emoji removed = label), 500 each. Noisy distant labels, YouTube skewed to 😂/❤ and partly non-English; small sets → wide CIs. |
| How did you make the paraphrases? Did you check them? | Qwen2.5-3B-Instruct, 3 sampled rewrites of 400 test tweets (20 per emoji). Automatic: embedding similarity, words kept, length, emoji leak → filter. By hand: 60 pairs (meaning kept, emoji still fits, fluent). 81% kept by the filter (median similarity 0.83, half the words changed). Hand check: *(fill in)*. |
| Which models were most / least consistent across paraphrases? | LoRA: 82% of predictions unchanged, all paraphrases agree for 71% of tweets, F1 unchanged. 0-shot: 51% / 33% (near chance, so close to noise). P1: 37% / 19%, F1 −4.3; P2: 49% / 31%, F1 −3.8. Best prompt: 49% / 30%, F1 +1.3 (CI includes 0). Word-based models break under rewording, and so does the best prompt: its examples are retrieved by TF-IDF word overlap, so new words bring new examples and a new answer. Only the fine-tuned LLM keeps its answers. |
| Why that stress test? What did it show? | Surface cues: half the tweets end in "@ Place", 44% have hashtags, and P2 showed the check-in is a 📷/📸 shortcut. Removing them tests understanding vs. shortcuts; `#`-only removal and typos are controls. LoRA lost under 1 point with both cues gone (🇺🇸 −7, 📷 −3), nothing from typos or dropping only the `#`: it uses the words, not the platform format. P1/P2 also lose little overall (P2 −1.5), with 🇺🇸 hit hardest (P1 −13), but change far more answers (56–57% unchanged vs. 80%). The best prompt: F1 unchanged or slightly up, but 59% unchanged (retrieval again). |
| What would you do to make the models more robust? Why should it work? | Let the model abstain (or show its top 3) when its confidence is low. It's free (we already have the 20 probabilities), and low confidence flags exactly the risky cases: the least confident quarter of LoRA's answers flips 34% of the time under paraphrase vs. 5% for the most confident, and is mostly wrong. Abstaining on the 20% least confident dev tweets raises LoRA's test accuracy 37.6 → 43.2, and the same threshold still helps on YouTube (62.6 → 67.1). Paraphrase voting, the other idea we tested, gained nothing (+0.1). |
| What do LLMs do here that P1/P2 couldn't? | Stay robust: far from the training domain (YouTube: LoRA −37% vs. −77% for the GRU, +9.6 points [+6.7, +15.4]) and under rewording (paraphrases: LoRA F1 unchanged, 82% same answers; P1/P2 −4 points, 37–49%). This needs fine-tuning: the retrieval-based best prompt keeps only 49%. In domain it only ties the GRU. |

## 9. AI-use log (add to the write-up)

| What | Tool | What we checked / changed ourselves |
|---|---|---|
| This guide (plan + split, write-up of steps 2, 3, 4a) | Claude Code | *(fill in)* |
| Code: `p3/common.py`, `lora.py`, `ood_build.py`, `ood.py`, `ood_baselines.py`, `compare.py`, Colab notebook | Claude Code | *(fill in)* |
| Choice of OOD sources and labelling rule; cutting the sweep to fit Colab time | Claude Code, decided together | *(fill in)* |
| Step 1 code (`p3/prompting/`), 4b/4c code, notebooks, tests, draft answers in this guide | Claude Code | Offline tests (39) on a tiny model; ran everything in Colab; LoRA retrain reproduced Ana-Elena's numbers; dev/test gap traced to duplicates; hand check of 60 paraphrases *(to fill in)*. *(Pravallika: add what you read or changed yourself)* |
| Step 5 analysis (`p3/selective.py`) and rationale; slides 1, 4b, 4c, 5 and the combined deck | Claude Code | Threshold fixed on dev, not test (only LoRA had dev predictions; others marked). *(Pravallika: check the numbers on the slides against `results/`)* |
| *(fill in)* | | |
