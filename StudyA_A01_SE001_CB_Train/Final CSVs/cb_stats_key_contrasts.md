# Statistical rigour pass — key contrasts

Paired bootstrap with 10,000 resamples, seed=42. Mean differences and 95% CIs are paired by session (or by subject for the held-out contrast). p-values are Holm-Bonferroni corrected over the 11 contrasts in this table.

| # | Contrast | Protocol | n | mean A | mean B | Δ (A−B) | 95% CI | p (Holm) | sig |
|---|----------|----------|---|--------|--------|---------|--------|----------|-----|
| 1 | c0 vs c4 pre_LM under LOSO | session | 65 | 0.5426 | 0.5201 | +0.0225 | [-0.0063, +0.0549] | 0.7920 | n.s. |
| 2 | c0 vs c4 pre_LM under strict LOSubO | subject | 65 | 0.4964 | 0.4739 | +0.0225 | [-0.0129, +0.0654] | 0.9050 | n.s. |
| 3 | c0 vs c3 pre_LM under LOSO | session | 65 | 0.5426 | 0.5247 | +0.0179 | [-0.0074, +0.0478] | 0.9050 | n.s. |
| 4 | c0 vs c3 pre_LM under strict LOSubO | subject | 65 | 0.4964 | 0.4813 | +0.0151 | [-0.0129, +0.0453] | 0.9050 | n.s. |
| 5 | sentence_LM beats pre_LM at c0 under LOSO | session | 65 | 0.5717 | 0.5426 | +0.0291 | [-0.0137, +0.0767] | 0.9050 | n.s. |
| 6 | sentence_LM beats pre_LM at c0 under strict LOSubO | subject | 65 | 0.5421 | 0.4964 | +0.0457 | [+0.0108, +0.0884] | 0.0540 | n.s. |
| 7 | sentence_LM c0 vs c2 (combo collapse, LOSO) | session | 65 | 0.5717 | 0.4475 | +0.1242 | [+0.0594, +0.1937] | 0.0011 | ** |
| 8 | sentence_LM c0 vs c2 (combo collapse, LOSubO) | subject | 65 | 0.5421 | 0.4147 | +0.1274 | [+0.0705, +0.1887] | 0.0011 | ** |
| 9 | char_LM vs pre_LM at c0 under LOSO | session | 65 | 0.5115 | 0.5426 | -0.0310 | [-0.0681, +0.0041] | 0.6784 | n.s. |
| 10 | char_LM vs pre_LM at c0 under strict LOSubO | subject | 65 | 0.4816 | 0.4964 | -0.0148 | [-0.0404, +0.0110] | 0.9050 | n.s. |
| 11 | Held-out test vs LOSubO c0 pre_LM (paired by subject) | heldout-vs-subject | 13 | 0.5832 | 0.4964 | +0.0868 | [-0.0159, +0.1940] | 0.6874 | n.s. |

*Significance: \*\*\* p < 0.001, \*\* p < 0.01, \* p < 0.05, n.s. = not significant.*
