## Q1 Closer 3B Summary — `temp_scale_ast` (T mean = 1.539)

- **v1.1.2 Env (raw):** AP `96.16 ± 0.91%`, HMM-6 AP `97.49%`, ECE `2.12%`, EM |err| `3.7 pp`, FA/h `10.0 -> 3.8`
  - **3K all_postv1 (raw):** Clip AP `99.58%`, Raw ECE `4.20%`, EM |err| `4.3 pp`, FPR@0.5/EM `5.1/5.9%`
  - **3K mic1_temporal (raw):** Clip AP `99.66%`, Raw ECE `3.51%`, EM |err| `3.7 pp`, FPR@0.5/EM `3.2/3.3%`
  - **3K mic2_pdm_hardware (raw):** Clip AP `99.82%`, Raw ECE `8.06%`, EM |err| `11.8 pp`, FPR@0.5/EM `12.5/24.3%`
  - **3K loc345_unseen_sites (raw):** Clip AP `97.86%`, Raw ECE `7.69%`, EM |err| `8.6 pp`, FPR@0.5/EM `13.9/16.7%`
  - **3K unseen_airframes (raw):** Clip AP `99.09%`, Raw ECE `4.49%`, EM |err| `4.1 pp`, FPR@0.5/EM `5.1/3.5%`
  - **ESC-50 2% (raw):** AP `51.10%`, ECE `29.34% -> EM 10.24%`, EM share `12.2%` (|err| `10.2 pp`)
  - **US8K 0% (raw):** FPR@0.5 `40.54%` (`291.9` FA/h)
- **v1.1.2 Env (temp_scaled):** AP `96.16 ± 0.91%`, HMM-6 AP `97.77%`, ECE `2.51%`, EM |err| `4.7 pp`, FA/h `10.0 -> 2.0`
  - **3K all_postv1 (temp_scaled):** Clip AP `99.62%`, Raw ECE `5.28%`, EM |err| `5.2 pp`, FPR@0.5/EM `5.1/6.4%`
  - **3K mic1_temporal (temp_scaled):** Clip AP `99.69%`, Raw ECE `4.45%`, EM |err| `3.8 pp`, FPR@0.5/EM `3.2/3.4%`
  - **3K mic2_pdm_hardware (temp_scaled):** Clip AP `99.87%`, Raw ECE `10.66%`, EM |err| `16.0 pp`, FPR@0.5/EM `12.5/34.9%`
  - **3K loc345_unseen_sites (temp_scaled):** Clip AP `97.92%`, Raw ECE `8.80%`, EM |err| `10.0 pp`, FPR@0.5/EM `13.9/18.0%`
  - **3K unseen_airframes (temp_scaled):** Clip AP `99.20%`, Raw ECE `6.34%`, EM |err| `4.8 pp`, FPR@0.5/EM `5.1/3.1%`
  - **ESC-50 2% (temp_scaled):** AP `51.10%`, ECE `32.54% -> EM 7.16%`, EM share `8.7%` (|err| `6.9 pp`)
  - **US8K 0% (temp_scaled):** FPR@0.5 `40.54%` (`291.9` FA/h)
