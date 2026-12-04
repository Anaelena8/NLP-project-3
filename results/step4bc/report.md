# Steps 4b + 4c: paraphrases and surface perturbations

Every perturbed tweet is compared with the same system's prediction on its original tweet. F1 in points; Δ = perturbed − original (negative = worse); consistency = prediction unchanged.

## 4b. Paraphrase quality

- 1200 paraphrases of 400 tweets; **977 kept (81%)** by the automatic filter (similarity ≥ 0.70, not identical, length ×0.5–2, no refusal).
- Median similarity to the original 0.83 (kept: 0.85); median share of original words kept 0.53; median length ratio 1.07.
- Flags: 6 identical, 26 added an emoji (removed), 2 refusals/chatter.
- Hand check: `data/para_handcheck.csv` not filled in yet.

## paraphrases (4b) (`para_test`)

| System | Seeds | F1 orig | F1 pert | Δ F1 | Δ 95% CI (seed 0) | Consistency | All paraphrases agree |
|---|---|---|---|---|---|---|---|
| Qwen 0-shot | 1 | 2.2 | 2.2 | +0.0 | [-1.0, +1.0] | 51% | 33% |
| Qwen + LoRA 10k | 3 | 10.1 | 10.2 | +0.1 ± 1.2 | [-2.5, -0.1] | 82% ± 3 | 71% ± 5 |

## no '@ Place' (`stress_no_location`)

| System | Seeds | F1 orig | F1 pert | Δ F1 | Δ 95% CI (seed 0) | Consistency | Consistency (changed tweets) | Δ F1 📷 📸 🎄 🇺🇸 |
|---|---|---|---|---|---|---|---|---|
| Qwen 0-shot | 1 | 1.3 | 1.3 | +0.0 | [-0.3, +0.4] | 75% | 51% | +0 +0 -1 +0 |
| Qwen + LoRA 10k | 3 | 11.8 | 11.5 | -0.3 ± 0.3 | [-0.8, +0.2] | 94% ± 2 | 88% ± 5 | -3 +1 +2 -2 |

## # removed, words kept (`stress_dehashtag`)

| System | Seeds | F1 orig | F1 pert | Δ F1 | Δ 95% CI (seed 0) | Consistency | Consistency (changed tweets) | Δ F1 📷 📸 🎄 🇺🇸 |
|---|---|---|---|---|---|---|---|---|
| Qwen 0-shot | 1 | 1.3 | 1.4 | +0.1 | [-0.2, +0.5] | 81% | 57% | +0 +3 +0 +2 |
| Qwen + LoRA 10k | 3 | 11.8 | 11.6 | -0.1 ± 0.1 | [-0.8, +0.3] | 95% ± 1 | 89% ± 3 | -2 -0 +0 +0 |

## no hashtags (`stress_no_hashtags`)

| System | Seeds | F1 orig | F1 pert | Δ F1 | Δ 95% CI (seed 0) | Consistency | Consistency (changed tweets) | Δ F1 📷 📸 🎄 🇺🇸 |
|---|---|---|---|---|---|---|---|---|
| Qwen 0-shot | 1 | 1.3 | 1.2 | -0.1 | [-0.4, +0.2] | 76% | 48% | +0 +3 -0 +0 |
| Qwen + LoRA 10k | 3 | 11.8 | 11.3 | -0.5 ± 0.2 | [-1.3, +0.1] | 92% ± 2 | 81% ± 4 | +0 +0 +1 -4 |

## no '@ Place', no hashtags (`stress_no_cues`)

| System | Seeds | F1 orig | F1 pert | Δ F1 | Δ 95% CI (seed 0) | Consistency | Consistency (changed tweets) | Δ F1 📷 📸 🎄 🇺🇸 |
|---|---|---|---|---|---|---|---|---|
| Qwen 0-shot | 1 | 1.3 | 1.7 | +0.4 | [-0.1, +1.0] | 56% | 44% | +0 +2 -0 +0 |
| Qwen + LoRA 10k | 3 | 11.8 | 10.9 | -0.9 ± 0.5 | [-1.9, -0.1] | 84% ± 5 | 80% ± 6 | -3 -0 +3 -7 |

## typos (10% of words) (`stress_typos`)

| System | Seeds | F1 orig | F1 pert | Δ F1 | Δ 95% CI (seed 0) | Consistency | Consistency (changed tweets) | Δ F1 📷 📸 🎄 🇺🇸 |
|---|---|---|---|---|---|---|---|---|
| Qwen 0-shot | 1 | 1.3 | 1.3 | +0.0 | [-0.2, +0.4] | 87% | 76% | +0 +1 -0 +0 |
| Qwen + LoRA 10k | 3 | 11.8 | 11.6 | -0.2 ± 0.1 | [-0.8, +0.2] | 95% ± 1 | 91% ± 3 | -1 +0 -1 -0 |

![robustness](fig_robustness.png)
