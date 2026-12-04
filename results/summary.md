# Summary (full run)

Regret = f(recommended) − f_min, where the recommended point is the tried point with the lowest *observed* value. Threshold for 'good enough': 0.1.

## B1: standard test functions

| objective | noise sd | method | runs | final regret, lowest observed: median [IQR] | final regret, GP pick: median [IQR] | final regret, best tried: median | experiments to regret ≤ 0.1 (median) | reached within budget | vs random: Mann–Whitney p |
|---|---|---|---|---|---|---|---|---|---|
| branin | 0.1 | ei | 20 | 0.021 [0.00895, 0.0328] | 0.015 [0.00548, 0.0332] | 0.00353 | 18 | 100% | 9.2e-08 |
| branin | 0.1 | ucb | 20 | 0.0282 [0.00786, 0.0651] | 0.0163 [0.00786, 0.0351] | 0.00847 | 22 | 100% | 1.1e-07 |
| branin | 0.1 | random | 20 | 0.909 [0.53, 2.48] | 0.909 [0.53, 2.48] | 0.909 | > 30 | 5% | – |
| branin | 0.1 | lhs | 20 | 0.799 [0.219, 1.92] | 0.799 [0.219, 1.92] | 0.799 | n/a | n/a | 0.36 |
| hartmann6 | 0.02 | ei | 20 | 0.0569 [0.0311, 0.176] | 0.0511 [0.0206, 0.152] | 0.0378 | 46 | 60% | 2.2e-07 |
| hartmann6 | 0.02 | ucb | 20 | 0.0345 [0.0135, 0.135] | 0.0173 [0.00559, 0.136] | 0.0166 | 52 | 60% | 9.2e-08 |
| hartmann6 | 0.02 | random | 20 | 1.56 [1.17, 1.67] | 1.56 [1.17, 1.67] | 1.56 | > 60 | 0% | – |
| hartmann6 | 0.02 | lhs | 20 | 1.48 [0.996, 1.73] | 1.48 [0.996, 1.73] | 1.48 | n/a | n/a | 0.74 |

## B2 (+B3): synthetic thin film, 40 experiments; ei_noiseless = GP assumes no noise

| objective | noise sd | method | runs | final regret, lowest observed: median [IQR] | final regret, GP pick: median [IQR] | final regret, best tried: median | experiments to regret ≤ 0.1 (median) | reached within budget | vs random: Mann–Whitney p |
|---|---|---|---|---|---|---|---|---|---|
| thinfilm | 0.05 | ei | 20 | 0.0865 [0.0238, 0.102] | 0.0712 [0.0138, 0.0946] | 0.0183 | 26 | 80% | 0.00014 |
| thinfilm | 0.05 | ucb | 20 | 0.0128 [0.00985, 0.0237] | 0.0128 [0.00975, 0.0222] | 0.0102 | 30 | 95% | 1.8e-06 |
| thinfilm | 0.05 | random | 20 | 0.179 [0.135, 0.232] | 0.178 [0.135, 0.232] | 0.178 | > 40 | 20% | – |
| thinfilm | 0.05 | lhs | 20 | 0.187 [0.134, 0.229] | 0.172 [0.134, 0.253] | 0.152 | n/a | n/a | 1 |
| thinfilm | 0.05 | ei_noiseless | 20 | 0.0783 [0.0348, 0.111] | 0.0805 [0.0288, 0.0942] | 0.0407 | 27 | 70% | 0.00034 |
| thinfilm | 0.15 | ei | 20 | 0.136 [0.113, 0.169] | 0.141 [0.0974, 0.157] | 0.0857 | > 40 | 20% | 0.022 |
| thinfilm | 0.15 | ucb | 20 | 0.166 [0.133, 0.218] | 0.175 [0.131, 0.207] | 0.107 | > 40 | 15% | 0.36 |
| thinfilm | 0.15 | random | 20 | 0.19 [0.143, 0.306] | 0.201 [0.143, 0.289] | 0.178 | > 40 | 15% | – |
| thinfilm | 0.15 | lhs | 20 | 0.234 [0.188, 0.329] | 0.198 [0.146, 0.275] | 0.152 | n/a | n/a | 0.21 |
| thinfilm | 0.15 | ei_noiseless | 20 | 0.147 [0.1, 0.18] | 0.142 [0.0878, 0.201] | 0.0776 | > 40 | 35% | 0.064 |
| thinfilm | 0.3 | ei | 20 | 0.248 [0.183, 0.332] | 0.24 [0.204, 0.295] | 0.117 | > 40 | 15% | 0.057 |
| thinfilm | 0.3 | ucb | 20 | 0.287 [0.17, 0.413] | 0.257 [0.209, 0.385] | 0.156 | > 40 | 10% | 0.51 |
| thinfilm | 0.3 | random | 20 | 0.404 [0.21, 0.494] | 0.324 [0.153, 0.444] | 0.178 | > 40 | 10% | – |
| thinfilm | 0.3 | lhs | 20 | 0.268 [0.201, 0.439] | 0.207 [0.146, 0.294] | 0.152 | n/a | n/a | 0.36 |
| thinfilm | 0.3 | ei_noiseless | 20 | 0.256 [0.14, 0.377] | 0.232 [0.143, 0.336] | 0.125 | > 40 | 20% | 0.06 |

## GP calibration on thin film: z of each new observation before it was made

| method | noise sd | observations in the GP | predictions | 95% interval coverage | mean z² |
|---|---|---|---|---|---|
| ei | 0.05 | 8–15 | 160 | 61% | 12.71 |
| ei | 0.05 | 16–23 | 160 | 81% | 6.30 |
| ei | 0.05 | 24–39 | 320 | 88% | 2.09 |
| ei | 0.15 | 8–15 | 160 | 60% | 13.30 |
| ei | 0.15 | 16–23 | 160 | 73% | 6.95 |
| ei | 0.15 | 24–39 | 320 | 88% | 1.66 |
| ei | 0.3 | 8–15 | 160 | 46% | 17.77 |
| ei | 0.3 | 16–23 | 160 | 68% | 7.90 |
| ei | 0.3 | 24–39 | 320 | 83% | 3.41 |
| ucb | 0.05 | 8–15 | 160 | 71% | 6.50 |
| ucb | 0.05 | 16–23 | 160 | 87% | 2.13 |
| ucb | 0.05 | 24–39 | 320 | 86% | 2.26 |
| ucb | 0.15 | 8–15 | 160 | 67% | 9.53 |
| ucb | 0.15 | 16–23 | 160 | 84% | 4.76 |
| ucb | 0.15 | 24–39 | 320 | 88% | 1.70 |
| ucb | 0.3 | 8–15 | 160 | 63% | 10.97 |
| ucb | 0.3 | 16–23 | 160 | 78% | 2.78 |
| ucb | 0.3 | 24–39 | 320 | 88% | 2.11 |
| ei_noiseless | 0.05 | 8–15 | 160 | 61% | 13.77 |
| ei_noiseless | 0.05 | 16–23 | 160 | 76% | 6.03 |
| ei_noiseless | 0.05 | 24–39 | 320 | 71% | 9.26 |
| ei_noiseless | 0.15 | 8–15 | 160 | 57% | 16.82 |
| ei_noiseless | 0.15 | 16–23 | 160 | 64% | 6.25 |
| ei_noiseless | 0.15 | 24–39 | 320 | 63% | 8.26 |
| ei_noiseless | 0.3 | 8–15 | 160 | 49% | 19.97 |
| ei_noiseless | 0.3 | 16–23 | 160 | 47% | 11.91 |
| ei_noiseless | 0.3 | 24–39 | 320 | 57% | 10.19 |

## B4: Branin embedded in D dimensions (D − 2 irrelevant), 40 experiments

| objective | noise sd | method | runs | final regret, lowest observed: median [IQR] | final regret, GP pick: median [IQR] | final regret, best tried: median | experiments to regret ≤ 0.1 (median) | reached within budget | vs random: Mann–Whitney p |
|---|---|---|---|---|---|---|---|---|---|
| branin_10d | 0.1 | ei | 20 | 0.0514 [0.0321, 0.145] | 0.0559 [0.0395, 0.215] | 0.042 | 36 | 65% | 5.2e-06 |
| branin_10d | 0.1 | random | 20 | 1.13 [0.51, 1.89] | 1.13 [0.51, 1.89] | 1.13 | > 40 | 10% | – |
| branin_2d | 0.1 | ei | 20 | 0.00802 [0.00263, 0.0167] | 0.0077 [0.00321, 0.0125] | 0.00196 | 20 | 100% | 6.8e-08 |
| branin_2d | 0.1 | random | 20 | 0.851 [0.49, 2.48] | 0.851 [0.49, 2.48] | 0.801 | > 40 | 5% | – |
| branin_6d | 0.1 | ei | 20 | 0.0538 [0.0281, 0.111] | 0.0538 [0.0281, 0.111] | 0.0296 | 31 | 75% | 2.9e-05 |
| branin_6d | 0.1 | random | 20 | 0.565 [0.133, 1.62] | 0.565 [0.133, 1.62] | 0.565 | > 40 | 20% | – |

## B5: replicate measurements, 40 measurements in total (thin film)

| noise sd | strategy | measurements | final regret median [IQR] | regret ≤ 0.1 | vs EI (lowest observed): p | vs EI (GP pick): p |
|---|---|---|---|---|---|---|
| 0.05 | ei (lowest observed) | 40 EI | 0.0865 [0.0238, 0.102] | 70% | – | 0.38 |
| 0.05 | ei (GP pick) | 40 EI | 0.0712 [0.0138, 0.0946] | 85% | 0.38 | – |
| 0.05 | lhs (lowest observed) | 40 LHS | 0.187 [0.134, 0.229] | 20% | 2.6e-05 | 1.4e-05 |
| 0.05 | lhs (GP pick) | 40 LHS | 0.172 [0.134, 0.253] | 20% | 2.9e-05 | 1.6e-05 |
| 0.05 | ei_confirm3x3 | 31 EI + 3×3 confirm | 0.0987 [0.0233, 0.111] | 50% | 0.51 | 0.13 |
| 0.05 | ei_confirm5x2 | 30 EI + 5×2 confirm | 0.09 [0.0271, 0.118] | 65% | 0.46 | 0.16 |
| 0.05 | ei_rep2 | 20 EI points × 2 replicates | 0.168 [0.111, 0.216] | 15% | 4.2e-05 | 1.3e-05 |
| 0.05 | lhs_confirm3x3 | 31 LHS + 3×3 confirm | 0.192 [0.166, 0.248] | 10% | 5.2e-06 | 3.5e-06 |
| 0.15 | ei (lowest observed) | 40 EI | 0.136 [0.113, 0.169] | 20% | – | 0.96 |
| 0.15 | ei (GP pick) | 40 EI | 0.141 [0.0974, 0.157] | 30% | 0.96 | – |
| 0.15 | lhs (lowest observed) | 40 LHS | 0.234 [0.188, 0.329] | 5% | 0.00012 | 0.00022 |
| 0.15 | lhs (GP pick) | 40 LHS | 0.198 [0.146, 0.275] | 15% | 0.015 | 0.018 |
| 0.15 | ei_confirm3x3 | 31 EI + 3×3 confirm | 0.155 [0.134, 0.195] | 10% | 0.16 | 0.19 |
| 0.15 | ei_confirm5x2 | 30 EI + 5×2 confirm | 0.187 [0.128, 0.22] | 10% | 0.074 | 0.076 |
| 0.15 | ei_rep2 | 20 EI points × 2 replicates | 0.164 [0.141, 0.247] | 15% | 0.06 | 0.064 |
| 0.15 | lhs_confirm3x3 | 31 LHS + 3×3 confirm | 0.192 [0.166, 0.261] | 10% | 0.0071 | 0.009 |
| 0.3 | ei (lowest observed) | 40 EI | 0.248 [0.183, 0.332] | 0% | – | 0.84 |
| 0.3 | ei (GP pick) | 40 EI | 0.24 [0.204, 0.295] | 0% | 0.84 | – |
| 0.3 | lhs (lowest observed) | 40 LHS | 0.268 [0.201, 0.439] | 5% | 0.34 | 0.42 |
| 0.3 | lhs (GP pick) | 40 LHS | 0.207 [0.146, 0.294] | 15% | 0.35 | 0.44 |
| 0.3 | ei_confirm3x3 | 31 EI + 3×3 confirm | 0.243 [0.21, 0.308] | 0% | 0.65 | 0.67 |
| 0.3 | ei_confirm5x2 | 30 EI + 5×2 confirm | 0.248 [0.215, 0.294] | 10% | 0.92 | 0.84 |
| 0.3 | ei_rep2 | 20 EI points × 2 replicates | 0.232 [0.171, 0.439] | 10% | 0.95 | 0.99 |
| 0.3 | lhs_confirm3x3 | 31 LHS + 3×3 confirm | 0.234 [0.182, 0.365] | 10% | 0.99 | 1 |
