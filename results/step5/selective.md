# Step 5 evidence: confidence as a warning signal

From saved predictions only (`p3/selective.py`). Confidence = the model's probability of its predicted emoji.

## 1. Abstain below a confidence threshold (threshold: answer 80% of dev tweets)

| System | Condition | Answered | Accuracy all → answered (abstained) | Macro-F1 all → answered | Top-3 accuracy |
|---|---|---|---|---|---|
| Qwen + LoRA 45k | test | 76% | 37.6 → **43.2** (19.9) | 23.1 → 24.7 | 64.3 |
| Qwen + LoRA 45k | ood_instagram | 73% | 26.4 → **28.6** (20.6) | 14.7 → 16.2 | 48.6 |
| Qwen + LoRA 45k | ood_youtube | 86% | 62.6 → **67.1** (35.2) | 14.5 → 13.4 | 81.6 |
| Qwen best prompt (threshold from test) | test | 80% | 23.3 → **25.9** (12.8) | 11.4 → 12.8 | 43.9 |
| Qwen best prompt (threshold from test) | ood_instagram | 75% | 15.4 → **16.2** (13.0) | 8.2 → 8.5 | 32.0 |
| Qwen best prompt (threshold from test) | ood_youtube | 86% | 47.0 → **51.7** (18.3) | 8.5 → 10.1 | 73.0 |
| P2 GRU (threshold from test) | test | 80% | 22.2 → **25.1** (10.8) | 22.1 → 23.8 | 49.6 |
| P2 GRU (threshold from test) | ood_instagram | 80% | 14.0 → **15.2** (9.0) | 14.6 → 16.3 | 35.2 |
| P2 GRU (threshold from test) | ood_youtube | 90% | 29.4 → **31.8** (7.8) | 4.9 → 5.1 | 55.6 |
| P1 bag-of-words (threshold from test) | test | 80% | 25.9 → **28.5** (15.8) | 19.2 → 21.0 | 50.9 |
| P1 bag-of-words (threshold from test) | ood_instagram | 76% | 17.4 → **18.9** (12.6) | 13.2 → 15.3 | 38.2 |
| P1 bag-of-words (threshold from test) | ood_youtube | 76% | 43.6 → **47.8** (30.3) | 8.5 → 9.1 | 66.8 |

## 2. Do low-confidence predictions flip more? (LoRA 10k, 3 seeds; quartiles of confidence on the original)

| Perturbation | Flip rate, lowest → highest confidence quartile | Accuracy by quartile | Flip rate if original was wrong / right |
|---|---|---|---|
| para_test | 34% → 17% → 13% → 5% | 6% → 6% → 13% → 41% | 19% / 13% |
| stress_no_cues | 39% → 22% → 13% → 10% | 15% → 21% → 30% → 48% | 22% / 17% |
| stress_typos | 22% → 8% → 4% → 2% | 14% → 21% → 31% → 47% | 11% / 6% |

## 3. Paraphrase vote (average over original + kept paraphrases; LoRA 10k, 400 tweets)

| | Macro-F1 | Accuracy |
|---|---|---|
| original only | 10.3 ± 2.1 | 14.7 ± 1.2 |
| original + paraphrases | 10.4 ± 2.4 | 14.5 ± 1.8 |

![selective](fig_selective.png)
