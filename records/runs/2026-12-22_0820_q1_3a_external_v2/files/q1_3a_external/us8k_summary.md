## NYC UrbanSound8K Zero-Aircraft False-Alarm Stress Test

| Model | Clips | Mean p | FPR@0.5 (%) | FA/h@0.5 | FPR@0.9 (%) | Top confuser class (FPR@0.5 %) |
|---|---:|---:|---:|---:|---:|---|
| cnn_ckpt | 8732 | 0.652 | 88.13 ± 16.24 | 634.5 | 12.11 | street_music (96.6%) |
| ast_ckpt | 8732 | 0.446 | 40.54 ± 9.43 | 291.9 | 10.21 | street_music (73.1%) |
| probe_ast | 8732 | 0.385 | 35.28 ± 10.51 | 254.0 | 13.97 | street_music (66.5%) |
| probe_efficientat | 8732 | 0.436 | 42.97 ± 8.88 | 309.4 | 20.30 | air_conditioner (61.9%) |
| probe_passt | 8732 | 0.352 | 31.93 ± 6.29 | 229.9 | 11.78 | street_music (65.6%) |
