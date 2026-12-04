# Step 1: prompting results (dev subset, 1,000 tweets)

All numbers in points (×100). sd and min–max over seeds; CI = 95% bootstrap over tweets (mean of the per-seed CIs). s / 1k = inference seconds per 1,000 tweets.

## framing

_2 of 6 runs finished._

| setting | macro-F1 | sd | min–max | seeds | 95% CI | acc | unparseable | prompt tokens | s / 1k |
|---|---|---|---|---|---|---|---|---|---|
| score / letter | 1.3 | – | 1.3–1.3 | 1 | [0.7, 1.8] | 2.5 | 0.0% | 229 | 14.8 |
| generate / letter | 1.2 | – | 1.2–1.2 | 1 | [0.7, 1.9] | 2.5 | 8.8% | 229 | 38.8 |

## instruction

| setting | macro-F1 | sd | min–max | seeds | 95% CI | acc | unparseable | prompt tokens | s / 1k |
|---|---|---|---|---|---|---|---|---|---|
| tutorial | 1.3 | – | 1.3–1.3 | 1 | [0.7, 1.8] | 2.5 | 0.0% | 229 | 14.8 |
| minimal | 2.5 | – | 2.5–2.5 | 1 | [1.7, 3.4] | 8.3 | 0.0% | 220 | 15.3 |
| task | 0.7 | – | 0.7–0.7 | 1 | [0.3, 1.3] | 2.3 | 0.0% | 241 | 16.2 |
| detailed | 1.8 | – | 1.8–1.8 | 1 | [1.2, 2.5] | 4.5 | 0.0% | 466 | 31.7 |

## k

| setting | macro-F1 | sd | min–max | seeds | 95% CI | acc | unparseable | prompt tokens | s / 1k |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2.5 | – | 2.5–2.5 | 1 | [1.7, 3.4] | 8.3 | 0.0% | 220 | 15.3 |
| 1 | 2.1 | 0.5 | 1.7–2.7 | 3 | [1.4, 2.8] | 4.3 | 0.0% | 255 | 19.0 |
| 5 | 1.4 | 0.3 | 1.1–1.8 | 3 | [0.8, 2.2] | 3.1 | 0.0% | 335 | 23.9 |
| 10 | 2.0 | 0.3 | 1.6–2.2 | 3 | [1.3, 2.7] | 4.5 | 0.0% | 463 | 33.3 |
| 20 | 2.4 | 0.7 | 1.6–3.1 | 3 | [1.6, 3.3] | 4.3 | 0.0% | 702 | 48.9 |
| 40 | 2.8 | 0.1 | 2.7–2.9 | 3 | [2.1, 3.6] | 9.4 | 0.0% | 1251 | 95.1 |

## choice

| setting | macro-F1 | sd | min–max | seeds | 95% CI | acc | unparseable | prompt tokens | s / 1k |
|---|---|---|---|---|---|---|---|---|---|
| random | 2.1 | 0.6 | 1.4–2.7 | 3 | [1.6, 2.6] | 10.3 | 0.0% | 1211 | 90.5 |
| stratified | 2.8 | 0.1 | 2.7–2.9 | 3 | [2.1, 3.6] | 9.4 | 0.0% | 1251 | 95.1 |
| similar | 12.3 | 3.1 | 10.3–15.8 | 3 | [9.9, 14.3] | 20.5 | 0.0% | 1201 | 108.6 |

## order

| setting | macro-F1 | sd | min–max | seeds | 95% CI | acc | unparseable | prompt tokens | s / 1k |
|---|---|---|---|---|---|---|---|---|---|
| random | 12.3 | 3.1 | 10.3–15.8 | 3 | [9.9, 14.3] | 20.5 | 0.0% | 1201 | 108.6 |
| grouped | 8.6 | 0.9 | 7.8–9.6 | 3 | [6.5, 10.6] | 17.7 | 0.0% | 1201 | 108.8 |
| similar_last | 14.1 | 0.0 | 14.1–14.1 | 3 | [11.4, 16.4] | 22.1 | 0.0% | 1201 | 108.1 |

## style

| setting | macro-F1 | sd | min–max | seeds | 95% CI | acc | unparseable | prompt tokens | s / 1k |
|---|---|---|---|---|---|---|---|---|---|
| inline | 14.1 | 0.0 | 14.1–14.1 | 3 | [11.4, 16.4] | 22.1 | 0.0% | 1201 | 108.1 |
| chat | 20.1 | 0.0 | 20.1–20.1 | 3 | [16.8, 22.8] | 28.1 | 0.0% | 1552 | 145.3 |

## sampling

_20 of 21 runs finished._

| setting | macro-F1 | sd | min–max | seeds | 95% CI | acc | unparseable | prompt tokens | s / 1k |
|---|---|---|---|---|---|---|---|---|---|
| False / 1.0 / 1.0 / 1 | 18.7 | 0.0 | 18.7–18.7 | 3 | [15.6, 21.3] | 25.3 | 0.1% | 1552 | 148.4 |
| True / 0.3 / 1.0 / 1 | 15.8 | 0.8 | 14.9–16.5 | 3 | [13.2, 18.0] | 21.4 | 0.2% | 1552 | 148.1 |
| True / 0.7 / 1.0 / 1 | 12.2 | 0.4 | 11.8–12.5 | 3 | [10.0, 14.2] | 15.9 | 1.9% | 1552 | 148.1 |
| True / 1.0 / 1.0 / 1 | 10.0 | 0.2 | 9.8–10.3 | 3 | [8.0, 11.8] | 12.4 | 6.0% | 1552 | 150.1 |
| True / 1.5 / 1.0 / 1 | 4.6 | 0.5 | 4.1–5.1 | 3 | [3.1, 6.2] | 4.4 | 49.9% | 1552 | 168.9 |
| True / 1.0 / 0.9 / 1 | 10.6 | 0.7 | 10.0–11.3 | 3 | [8.6, 12.4] | 13.5 | 1.0% | 1552 | 148.5 |
| True / 0.7 / 1.0 / 5 | 12.9 | 0.6 | 12.5–13.3 | 2 | [10.7, 15.0] | 17.6 | 0.0% | 1552 | 678.4 |

## Chosen setting

`prompt_qwen-0.5b_score_letter_minimal_k40_similar_similar_last_chat`

```json
{'model': 'qwen-0.5b', 'mode': 'score', 'label_format': 'letter', 'instruction': 'minimal', 'k': 40, 'choice': 'similar', 'order': 'similar_last', 'style': 'chat', 'seed': 0, 'do_sample': False, 'temperature': 1.0, 'top_p': 1.0, 'n_samples': 1, 'max_new_tokens': 10, 'score_norm': 'sum'}
```

## Final setting on test and OOD (3 seeds)

- test: macro-F1 11.4 ± 0.0 (3 seeds)
- ood_instagram: macro-F1 8.2 ± 0.0 (3 seeds)
- ood_youtube: macro-F1 8.5 ± 0.0 (3 seeds)
