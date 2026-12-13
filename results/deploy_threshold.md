## Label-free threshold adaptation per recording (mean over runs x 6 recordings)

| Variant | Method | FPR % | FNR % | F1 % | False alarms / h | runs x sites |
|---|---|---|---|---|---|---|
| ast | val | 8.9 | 6.2 | 82.7 | 53 | 90 |
| ast | half | 2.2 | 11.5 | 89.2 | 13 | 90 |
| ast | em | 0.9 | 16.0 | 89.1 | 5 | 90 |
| ast | gmm | 6.1 | 6.3 | 85.6 | 36 | 90 |
| ast | otsu | 2.6 | 10.8 | 89.1 | 16 | 90 |
| ast | oracle | 1.3 | 9.7 | 92.4 | 7 | 90 |
| cnn_mfcc | val | 44.8 | 5.6 | 58.4 | 259 | 90 |
| cnn_mfcc | half | 31.2 | 5.6 | 66.9 | 181 | 90 |
| cnn_mfcc | em | 59.5 | 14.6 | 46.9 | 341 | 90 |
| cnn_mfcc | gmm | 6.6 | 15.5 | 80.9 | 39 | 90 |
| cnn_mfcc | otsu | 3.3 | 26.5 | 78.9 | 20 | 90 |
| cnn_mfcc | oracle | 2.5 | 16.2 | 86.2 | 14 | 90 |

EM prior estimate vs true aircraft share per recording (mean over runs):

| Variant | Recording | true % | EM estimate % |
|---|---|---|---|
| ast | 1_AUDIO.wav | 18.8 | 18.5 |
| ast | 2_AUDIO.wav | 13.6 | 12.5 |
| ast | 3_AUDIO.wav | 24.2 | 18.3 |
| ast | 4_AUDIO.wav | 23.4 | 19.2 |
| ast | 5_AUDIO.wav | 14.1 | 14.9 |
| ast | 6_AUDIO.wav | 26.6 | 21.9 |
| cnn_mfcc | 1_AUDIO.wav | 18.8 | 67.0 |
| cnn_mfcc | 2_AUDIO.wav | 13.6 | 34.6 |
| cnn_mfcc | 3_AUDIO.wav | 24.2 | 77.0 |
| cnn_mfcc | 4_AUDIO.wav | 23.4 | 53.0 |
| cnn_mfcc | 5_AUDIO.wav | 14.1 | 87.9 |
| cnn_mfcc | 6_AUDIO.wav | 26.6 | 79.3 |

## Temporal smoothing per site (label-free; mean over runs)

| Variant | Method | env AP % | FPR % | FNR % | F1 % | False alarms / h |
|---|---|---|---|---|---|---|
| ast | raw (EM thr) | 95.63 | 0.9 | 16.0 | 89.1 | 5.4 |
| ast | med5 (EM thr) | 96.95 | 0.2 | 15.7 | 90.7 | 1.3 |
| ast | hmm3 | 96.87 | 0.9 | 12.0 | 91.5 | 5.2 |
| ast | hmm6 | 97.13 | 0.8 | 11.6 | 91.9 | 4.9 |
| ast | hmm12 | 97.31 | 0.7 | 11.5 | 92.1 | 4.5 |
| cnn_mfcc | raw (EM thr) | 87.85 | 59.5 | 14.6 | 46.9 | 340.6 |
| cnn_mfcc | med5 (EM thr) | 90.77 | 59.2 | 14.7 | 47.2 | 338.7 |
| cnn_mfcc | hmm3 | 78.06 | 59.4 | 8.3 | 52.0 | 339.9 |
| cnn_mfcc | hmm6 | 79.80 | 58.3 | 6.6 | 53.5 | 333.5 |
| cnn_mfcc | hmm12 | 79.46 | 55.8 | 6.3 | 54.4 | 319.8 |
