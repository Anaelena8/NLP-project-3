| System | Seeds | Test macro-F1 | 95% CI (seed 0) | Instagram | YouTube | Drop Insta / YT | Trainable params | Train (min) | Inference (s / 1k tweets) | Hardware |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 bag-of-words + bigrams | 1 | 19.2 | [17.3, 20.9] | 13.2 | 8.5 | -6.0 / -10.6 | – | 0.2 | – | M4 laptop CPU |
| P2 GRU, GloVe | 3 | 21.6 ± 0.6 | [20.2, 23.7] | 12.3 ± 2.1 | 4.9 ± 0.3 | -9.2 / -16.6 | – | 1.7 | – | M4 laptop CPU |
| Qwen 0.5B, 0-shot | 1 | 1.3 | [0.9, 1.7] | 1.5 | 1.5 | +0.2 / +0.2 | – | – | 16.0 | Tesla T4 |
| Qwen 0.5B, best prompt (step 1) | 1 | 11.4 | [10.1, 12.8] | 8.2 | 8.5 | -3.2 / -2.9 | – | – | 147.0 | Tesla T4 |
| Qwen + LoRA, 10k tweets | 3 | 11.9 ± 1.5 | [11.0, 13.4] | 7.7 ± 2.0 | 9.9 ± 0.9 | -4.2 / -2.0 | 8.8M | 9.2 | 23.5 | Tesla T4 |
| Qwen + LoRA, 45k tweets | 1 | 23.1 | [21.4, 24.7] | 14.7 | 14.5 | -8.4 / -8.6 | 8.8M | 41.0 | 23.0 | Tesla T4 |

Paired bootstrap, seed-0 runs, macro-F1 difference (A − B) in points:

- lora_r16_attn_mlp vs base_0shot (test): +11.0 [+9.7, +12.2], P(A better) = 1.00
- lora_r16_attn_mlp vs base_0shot (ood_instagram): +7.4 [+3.4, +11.3], P(A better) = 1.00
- lora_r16_attn_mlp vs base_0shot (ood_youtube): +9.4 [+6.8, +13.9], P(A better) = 1.00
- lora_r16_attn_mlp_full vs lora_r16_attn_mlp (test): +10.8 [+9.1, +12.5], P(A better) = 1.00
- lora_r16_attn_mlp_full vs lora_r16_attn_mlp (ood_instagram): +5.8 [+1.6, +9.9], P(A better) = 1.00
- lora_r16_attn_mlp_full vs lora_r16_attn_mlp (ood_youtube): +3.5 [-0.0, +8.3], P(A better) = 0.97
- lora_r16_attn_mlp_full vs p2_gru (test): +1.0 [-1.0, +3.0], P(A better) = 0.85
- lora_r16_attn_mlp_full vs p2_gru (ood_instagram): +0.1 [-3.7, +4.0], P(A better) = 0.56
- lora_r16_attn_mlp_full vs p2_gru (ood_youtube): +9.6 [+6.7, +15.4], P(A better) = 1.00
- lora_r16_attn_mlp_full vs p1_bow (test): +3.9 [+1.8, +5.9], P(A better) = 1.00
- lora_r16_attn_mlp_full vs p1_bow (ood_instagram): +1.5 [-3.1, +6.4], P(A better) = 0.77
- lora_r16_attn_mlp_full vs p1_bow (ood_youtube): +5.9 [+2.7, +11.7], P(A better) = 1.00
- lora_r16_attn_mlp vs p1_bow (test): -6.9 [-8.7, -5.0], P(A better) = 0.00
- lora_r16_attn_mlp vs p1_bow (ood_instagram): -4.3 [-8.4, +0.5], P(A better) = 0.04
- lora_r16_attn_mlp vs p1_bow (ood_youtube): +2.4 [-0.4, +6.9], P(A better) = 0.96
- p2_gru vs p1_bow (test): +2.9 [+0.6, +5.1], P(A better) = 1.00
- p2_gru vs p1_bow (ood_instagram): +1.4 [-2.9, +5.9], P(A better) = 0.76
- p2_gru vs p1_bow (ood_youtube): -3.7 [-6.3, -1.3], P(A better) = 0.00
- prompt_best vs base_0shot (test): +10.1 [+8.8, +11.5], P(A better) = 1.00
- prompt_best vs base_0shot (ood_instagram): +6.8 [+3.0, +9.9], P(A better) = 1.00
- prompt_best vs base_0shot (ood_youtube): +7.0 [+4.7, +10.8], P(A better) = 1.00
- lora_r16_attn_mlp vs prompt_best (test): +0.9 [-0.7, +2.3], P(A better) = 0.86
- lora_r16_attn_mlp vs prompt_best (ood_instagram): +0.6 [-2.8, +4.5], P(A better) = 0.63
- lora_r16_attn_mlp vs prompt_best (ood_youtube): +2.4 [-0.9, +6.5], P(A better) = 0.92
- lora_r16_attn_mlp_full vs prompt_best (test): +11.7 [+9.8, +13.5], P(A better) = 1.00
- lora_r16_attn_mlp_full vs prompt_best (ood_instagram): +6.5 [+2.8, +10.7], P(A better) = 1.00
- lora_r16_attn_mlp_full vs prompt_best (ood_youtube): +5.9 [+2.4, +11.2], P(A better) = 1.00
