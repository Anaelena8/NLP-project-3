# Step 1: 0-shot and few-shot prompting (Pravallika)

What the step-1 code does, which notebook question each experiment answers, and how to run it.
Everything is built on the shared setup in `p3/common.py`: same model, same subsets, same prompt,
same scoring, same metrics, same output files. **The default setting is exactly `base_0shot`**
(a test checks that it gives the same probabilities as `common.score`), so every step-1 number is a
controlled change from the step-2 reference point.

## The pipeline

```
tweet ─► instruction (tutorial = common.INSTRUCTION / minimal / task / detailed; lists the 20 options)
       + k demos from TRAIN  (choice: random / stratified / similar · order: random / grouped / similar-last
                              · style: inline = common.add_examples / chat turns)
       ─► chat template ─► Qwen2.5-0.5B-Instruct (common.load_model)
            ├─ score:    log P(answer | prompt) for the 20 answers ─► argmax   (letters: = common.score)
            └─ generate: greedy or sampled answer ─► parse (letter / emoji / name) ─► label or −1
       ─► common.evaluate: macro-F1 + bootstrap 95% CI, accuracy, unparseable rate
       ─► common.save_preds (preds/<system>__<split>.npz) + common.log_run (runs.jsonl)
```

## Which experiment answers which question

All on the **dev subset** (1,000 validation tweets). Each experiment changes one factor relative to
the current base; the winner (best mean dev macro-F1) becomes the base for the next one. On a tie
the base is kept. `framing` is the exception: it is reported but not adopted, so the base keeps the
shared multiple-choice letters with scoring, the format LoRA is trained on (prompting vs. LoRA stays
comparable, and a 0-shot comparison of a near-chance model is weak evidence for changing everything after it). The test subset is used once, at the end (`final`).

| Notebook question | Experiment | Settings | Runs |
|---|---|---|---|
| How do you frame classification as prompting? | `framing` | answer = letter A–T (multiple choice) / emoji / name, × score the 20 answers / generate and parse | 6 |
| Does the instruction matter? | `instruction` | tutorial (shared) / minimal / task (explains the removed emoji) / detailed (+ what each emoji is used for) | 4 |
| Does the number of demos matter? | `k` | 0, 1, 5, 10, 20, 40 (stratified) | 16 |
| Does the choice of demos matter? | `choice` | random (imbalanced like train) / stratified (balanced) / similar (TF-IDF nearest train tweets) | 9 |
| Does the order matter? | `order` | random / grouped by emoji / most similar last | 9 |
| (extra) How are demos shown? | `style` | inline in the system prompt (tutorial, shared) / as chat turns | 6 |
| Do sampling parameters matter? | `sampling` | greedy; T = 0.3, 0.7, 1.0, 1.5; T = 1 + top-p 0.9; T = 0.7 × 5 samples + majority vote | 19 |
| Which LLM and why? (other family) | `models` | SmolLM2-360M, Llama-3.2-1B, Qwen2.5-1.5B (size reference) with the chosen prompt | 3 × seeds |

Seeds 0, 1, 2 change which demos are drawn, their order and the sampling noise; deterministic
settings (0-shot scoring / greedy) run once. The spread over seeds is part of the answer: if two
orders differ by less than the seed spread, we can't say the order matters.

## Design choices (for the oral)

- **Same model as LoRA (Qwen 0.5B).** Prompting vs. LoRA then compares two ways of adapting one
  model. `models` checks whether another family of similar size prompts better; it is reported but
  not adopted.
- **Score vs. generate.** Scoring ranks the 20 fixed answers by log-probability: no invalid outputs,
  no sampling, one forward pass with letters. Generation is how a chatbot user would ask; it can
  answer off-list (counted wrong, rate reported). The gap between the two shows how much of the
  error is *format following* rather than *not knowing*.
- **Letters vs. emoji vs. names.** Letters make it a multiple-choice question (one token per
  answer, but the model must map letter ↔ emoji, which small models are bad at). Emoji/name answers
  are the label itself but take several tokens; `score_norm` = sum (default) or mean log-prob.
- **Parser** (`labels.py`): accepts any surface form (letter, emoji, or name), earliest match wins.
  `common.parse_letter` takes the first character, so "I think it's (E)" would become (I).
- **Unparseable = wrong, not a 21st class.** Changed in `common.macro_f1`: sklearn's default would
  add −1 to the macro average as an extra class with F1 = 0 and lower every generation score.
- **Stratified demos by default**: random demos follow the train imbalance (~21% ❤), so with k = 5
  most emojis are never shown. `choice` tests whether that matters.
- **Similar demos** (TF-IDF cosine over the 45k train tweets): retrieval-augmented prompting.
  Expectation: helps the topical emojis (🎄, 🇺🇸, 📷 "@ Place" check-ins) most, the hearts least.
- **Winner's curse**: choosing the best of many settings on dev overestimates it (P2: 23.5 on dev →
  22.4 fresh), so the final setting is scored once on the separate test subset.

## How to run

On Colab (free T4), like step 2: open `colab/step1_prompting.ipynb` → *Runtime → Change runtime
type → T4 GPU* → *Run all*. Finished runs are skipped, so after a disconnect just run all again.
At the end it downloads `step1_results.zip`: unzip into `results/step1/` and commit; then
`python p3/compare.py` adds `prompt_best` to the step-3 table.

Single commands (from the repo root):

```bash
python -m p3.prompting.sweep --out OUT --experiment all --dry_run            # list every setting
python -m p3.prompting.sweep --out OUT --experiment framing --limit 50       # smoke test
python -m p3.prompting.run   --out OUT --set k=20 choice=similar --seeds 0 1 2
python -m p3.prompting.sweep --out OUT --experiment final                    # test + OOD, 3 seeds
python -m p3.prompting.analyze --out OUT                                     # OUT/step1_summary.md + figures
pip install pytest tokenizers && python -m pytest tests -q                   # offline tests, CPU, ~2 min
```

## What step 1 hands to the other steps

- `preds/prompt_best*__test.npz`, `__ood_instagram`, `__ood_youtube` + `runs.jsonl` lines: picked up
  by `compare.py` (steps 3 and 4a).
- `p3.prompting.predict.PromptClassifier(PromptConfig.load("step1_best.json"))` with `.predict(texts)` /
  `.predict_proba(texts)`: the step-4b/4c tests can run the best prompt like any other system.

## Not verified yet

Tested with a tiny random model on CPU (tests in tests/test_prompting.py: parsing, prompts, demo selection, the scoring maths,
batching, output files, how the base is chosen). No real-model numbers yet: run the smoke test cell
first and read a few raw outputs before the long runs.
