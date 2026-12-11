## Label-free threshold adaptation per recording (mean over runs x 6 recordings)

| Variant | Method | FPR % | FNR % | F1 % | False alarms / h | runs x sites |
|---|---|---|---|---|---|---|
| ast | val | 8.9 | 6.2 | 82.7 | 53 | 90 |
| ast | half | 2.2 | 11.5 | 89.2 | 13 | 90 |
| ast | em | 1.7 | 13.3 | 89.4 | 10 | 90 |
| ast | gmm | 6.1 | 6.3 | 85.6 | 36 | 90 |
| ast | otsu | 2.6 | 10.8 | 89.1 | 16 | 90 |
| ast | oracle | 1.3 | 9.7 | 92.4 | 7 | 90 |
| cnn_mfcc | val | 44.8 | 5.6 | 58.4 | 259 | 90 |
| cnn_mfcc | half | 31.2 | 5.6 | 66.9 | 181 | 90 |
| cnn_mfcc | em | 88.3 | 0.7 | 38.9 | 507 | 90 |
| cnn_mfcc | gmm | 6.6 | 15.5 | 80.9 | 39 | 90 |
| cnn_mfcc | otsu | 3.3 | 26.5 | 78.9 | 20 | 90 |
| cnn_mfcc | oracle | 2.5 | 16.2 | 86.2 | 14 | 90 |

EM prior estimate vs true aircraft share per recording (mean over runs):

| Variant | Recording | true % | EM estimate % |
|---|---|---|---|
| ast | 1_AUDIO.wav | 18.8 | 19.6 |
| ast | 2_AUDIO.wav | 13.6 | 13.2 |
| ast | 3_AUDIO.wav | 24.2 | 19.6 |
| ast | 4_AUDIO.wav | 23.4 | 20.3 |
| ast | 5_AUDIO.wav | 14.1 | 18.8 |
| ast | 6_AUDIO.wav | 26.6 | 23.2 |
| cnn_mfcc | 1_AUDIO.wav | 18.8 | 88.0 |
| cnn_mfcc | 2_AUDIO.wav | 13.6 | 82.1 |
| cnn_mfcc | 3_AUDIO.wav | 24.2 | 95.9 |
| cnn_mfcc | 4_AUDIO.wav | 23.4 | 89.6 |
| cnn_mfcc | 5_AUDIO.wav | 14.1 | 96.4 |
| cnn_mfcc | 6_AUDIO.wav | 26.6 | 91.5 |

## Temporal smoothing per site (label-free; mean over runs)

| Variant | Method | env AP % | FPR % | FNR % | F1 % | False alarms / h |
|---|---|---|---|---|---|---|
| ast | raw (EM thr) | 95.63 | 1.7 | 13.3 | 89.4 | 10.3 |
| ast | med5 (EM thr) | 96.95 | 0.9 | 12.6 | 91.4 | 5.2 |
| ast | hmm3 | 96.78 | 1.7 | 10.3 | 91.1 | 10.2 |
| ast | hmm6 | 96.99 | 1.6 | 9.8 | 91.7 | 9.7 |
| ast | hmm12 | 97.12 | 1.5 | 9.5 | 92.1 | 9.3 |
| cnn_mfcc | raw (EM thr) | 87.85 | 88.3 | 0.7 | 38.9 | 507.1 |
| cnn_mfcc | med5 (EM thr) | 90.77 | 88.3 | 0.6 | 39.2 | 507.1 |
| cnn_mfcc | hmm3 | 83.27 | 88.6 | 0.4 | 38.5 | 509.0 |
| cnn_mfcc | hmm6 | 85.31 | 87.6 | 0.4 | 38.8 | 503.3 |
| cnn_mfcc | hmm12 | 86.10 | 86.8 | 0.4 | 39.1 | 499.1 |
