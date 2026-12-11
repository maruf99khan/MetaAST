## Audibility: miss rates of aircraft clips by ADS-B metadata (out-of-fold, mean over seeds)

Clip missed = mean-over-seeds max window score < 0.5. Window miss = share of 5-s windows < 0.5.

### Altitude (quartiles, ft)

| Group | n clips | ast clip miss % | ast window miss % | cnn_mfcc clip miss % | cnn_mfcc window miss % |
|---|---|---|---|---|---|
| (-225.001, 3100.0] | 137 | 2.2 | 10.3 | 2.2 | 9.1 |
| (3100.0, 3275.0] | 129 | 0.8 | 11.0 | 2.3 | 12.1 |
| (3275.0, 3500.0] | 139 | 0.7 | 12.4 | 2.2 | 16.8 |
| (3500.0, 5675.0] | 121 | 0.0 | 14.4 | 2.5 | 30.3 |

### MTOW

| Group | n clips | ast clip miss % | ast window miss % | cnn_mfcc clip miss % | cnn_mfcc window miss % |
|---|---|---|---|---|---|
| heavy >50 t | 297 | 0.0 | 8.5 | 0.0 | 12.5 |
| light <5.7 t | 66 | 6.1 | 28.0 | 13.6 | 29.1 |
| medium 5.7-50 t | 163 | 0.6 | 11.9 | 1.8 | 19.5 |

### Engine type

| Group | n clips | ast clip miss % | ast window miss % | cnn_mfcc clip miss % | cnn_mfcc window miss % |
|---|---|---|---|---|---|
| Piston | 29 | 13.8 | 52.1 | 31.0 | 52.2 |
| Turbofan | 397 | 0.0 | 8.5 | 0.0 | 12.7 |
| Turboprop | 96 | 1.0 | 14.2 | 3.1 | 22.7 |
| Turboshaft | 4 | 0.0 | 9.2 | 0.0 | 13.8 |

### Engine count

| Group | n clips | ast clip miss % | ast window miss % | cnn_mfcc clip miss % | cnn_mfcc window miss % |
|---|---|---|---|---|---|
| 1 | 31 | 6.5 | 17.3 | 6.5 | 15.6 |
| 2 | 492 | 0.6 | 11.7 | 2.0 | 16.7 |
| 4 | 3 | 0.0 | 7.2 | 0.0 | 39.3 |

### Miss probability vs altitude (logistic slope, log-odds per 10x altitude)

| Variant | slope | bootstrap SE | n clips |
|---|---|---|---|
| ast | 0.01 | 0.37 | 526 |
| cnn_mfcc | 1.05 | 1.44 | 526 |
