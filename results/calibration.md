## Calibration of window scores (mean ± SD over runs)

ECE: 15 equal-mass bins, in %. Brier and NLL x100. 'src' = labelled source windows (the run's test fold). 'prior-corrected' maps the class-balanced scores to the source aircraft share; 'platt' is fitted on the same source windows, so its src columns are in-sample.

| Variant | Scores | src ECE | src Brier | src NLL | env ECE | env Brier | env NLL | runs |
|---|---|---|---|---|---|---|---|---|
| ast | raw | 9.42 ± 8.37 | 7.56 ± 6.35 | 29.93 ± 23.04 | 2.64 ± 1.47 | 3.48 ± 0.89 | 14.52 ± 3.39 | 15 |
| ast | prior-corrected | 6.38 ± 5.19 | 5.56 ± 4.30 | 20.29 ± 14.02 |  |  |  | 15 |
| ast | raw + em |  |  |  | 3.08 ± 1.15 | 3.50 ± 0.59 | 16.43 ± 3.53 | 15 |
| ast | platt | 0.79 ± 0.61 | 3.62 ± 2.48 | 11.80 ± 7.23 | 12.85 ± 10.86 | 8.35 ± 6.66 | 30.53 ± 23.73 | 15 |
| ast | platt (bal 0.5) | 4.15 ± 3.08 | 4.45 ± 3.21 | 14.52 ± 9.29 | 6.45 ± 6.19 | 5.18 ± 3.52 | 19.27 ± 12.11 | 15 |
| ast | platt + em |  |  |  | 4.49 ± 5.54 | 4.65 ± 3.70 | 18.25 ± 13.66 | 15 |
| cnn_mfcc | raw | 24.89 ± 10.08 | 14.51 ± 4.37 | 45.17 ± 11.77 | 33.71 ± 8.16 | 19.60 ± 5.83 | 57.33 ± 13.12 | 15 |
| cnn_mfcc | prior-corrected | 17.53 ± 4.88 | 12.45 ± 2.30 | 38.06 ± 5.96 |  |  |  | 15 |
| cnn_mfcc | raw + em |  |  |  | 47.86 ± 24.75 | 44.77 ± 26.15 | 460.21 ± 380.67 | 15 |
| cnn_mfcc | platt | 2.03 ± 1.01 | 5.77 ± 2.09 | 18.85 ± 6.01 | 38.07 ± 26.40 | 32.06 ± 26.21 | 135.96 ± 139.40 | 15 |
| cnn_mfcc | platt (bal 0.5) | 7.43 ± 2.16 | 7.32 ± 2.38 | 23.56 ± 6.65 | 28.48 ± 26.40 | 24.08 ± 24.22 | 94.90 ± 106.33 | 15 |
| cnn_mfcc | platt + em |  |  |  | 31.12 ± 30.71 | 29.84 ± 30.12 | 303.88 ± 429.60 | 15 |

## Label-free aircraft-share estimation per recording (mean over runs x 6 recordings)

| Variant | Method | abs. error of share (points) | FPR % | FNR % | F1 % | false alarms / h | runs x sites |
|---|---|---|---|---|---|---|---|
| ast | em | 3.4 | 0.9 | 16.0 | 89.1 | 5 | 90 |
| ast | platt_em | 4.9 | 4.1 | 10.7 | 88.1 | 24 | 90 |
| ast | bbse | 3.9 | 1.3 | 14.7 | 89.2 | 8 | 90 |
| ast | cc | 2.8 | 2.2 | 11.5 | 89.2 | 13 | 90 |
| cnn_mfcc | em | 47.3 | 59.5 | 14.6 | 46.9 | 341 | 90 |
| cnn_mfcc | platt_em | 31.9 | 37.3 | 14.1 | 62.3 | 216 | 90 |
| cnn_mfcc | bbse | 27.4 | 28.1 | 46.5 | 36.4 | 164 | 90 |
| cnn_mfcc | cc | 24.5 | 31.2 | 5.6 | 66.9 | 181 | 90 |

Per recording: true aircraft share vs estimates (%, mean over runs):

| Variant | Recording | true | em | platt_em | bbse | cc |
|---|---|---|---|---|---|---|
| ast | 1_AUDIO.wav | 18.8 | 18.5 | 22.5 | 21.9 | 19.7 |
| ast | 2_AUDIO.wav | 13.6 | 12.5 | 14.3 | 14.7 | 13.6 |
| ast | 3_AUDIO.wav | 24.2 | 18.3 | 21.9 | 22.3 | 20.1 |
| ast | 4_AUDIO.wav | 23.4 | 19.2 | 22.0 | 23.2 | 21.0 |
| ast | 5_AUDIO.wav | 14.1 | 14.9 | 27.6 | 21.4 | 18.9 |
| ast | 6_AUDIO.wav | 26.6 | 21.9 | 25.6 | 26.1 | 23.4 |
| cnn_mfcc | 1_AUDIO.wav | 18.8 | 67.0 | 43.4 | 31.6 | 45.4 |
| cnn_mfcc | 2_AUDIO.wav | 13.6 | 34.6 | 36.0 | 18.7 | 26.8 |
| cnn_mfcc | 3_AUDIO.wav | 24.2 | 77.0 | 53.0 | 38.7 | 44.7 |
| cnn_mfcc | 4_AUDIO.wav | 23.4 | 53.0 | 42.8 | 21.8 | 34.8 |
| cnn_mfcc | 5_AUDIO.wav | 14.1 | 87.9 | 65.5 | 62.2 | 65.2 |
| cnn_mfcc | 6_AUDIO.wav | 26.6 | 79.3 | 48.2 | 33.5 | 47.4 |

## Stage 2 (HMM, 30-s events) on raw vs Platt-calibrated scores: pooled env AP % (mean ± SD over runs)

| Variant | raw | HMM on raw | HMM on Platt | runs |
|---|---|---|---|---|
| ast | 95.63 ± 1.18 | 97.13 ± 0.99 | 96.84 ± 1.34 | 15 |
| cnn_mfcc | 87.85 ± 3.00 | 79.80 ± 13.07 | 88.01 ± 5.90 | 15 |
