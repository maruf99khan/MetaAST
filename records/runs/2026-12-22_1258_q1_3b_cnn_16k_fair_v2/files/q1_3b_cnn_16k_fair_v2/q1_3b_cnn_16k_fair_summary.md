## Q1 Closer 3B Summary — `cnn_16k_fair` (T mean = 0.578)

- **v1.1.2 Env (last_epoch diagnostic):** AP `89.87 ± 1.64%`, ECE `21.35%`
- **v1.1.2 Env (raw):** AP `85.86 ± 3.20%`, HMM-6 AP `82.09%`, ECE `31.90%`, EM |err| `42.0 pp`, FA/h `131.7 -> 293.9`
  - **3K all_postv1 (raw):** Clip AP `84.63%`, Raw ECE `16.89%`, EM |err| `35.1 pp`, FPR@0.5/EM `17.2/87.7%`
  - **3K mic1_temporal (raw):** Clip AP `83.99%`, Raw ECE `16.14%`, EM |err| `39.3 pp`, FPR@0.5/EM `20.2/89.5%`
  - **3K mic2_pdm_hardware (raw):** Clip AP `95.17%`, Raw ECE `22.74%`, EM |err| `25.4 pp`, FPR@0.5/EM `5.4/55.6%`
  - **3K loc345_unseen_sites (raw):** Clip AP `73.25%`, Raw ECE `19.47%`, EM |err| `41.0 pp`, FPR@0.5/EM `16.9/60.0%`
  - **3K unseen_airframes (raw):** Clip AP `70.39%`, Raw ECE `22.20%`, EM |err| `34.2 pp`, FPR@0.5/EM `17.2/50.8%`
  - **ESC-50 2% (raw):** AP `7.32%`, ECE `64.59% -> EM 88.99%`, EM share `91.0%` (|err| `89.0 pp`)
  - **US8K 0% (raw):** FPR@0.5 `91.73%` (`660.5` FA/h)
- **v1.1.2 Env (temp_scaled):** AP `85.86 ± 3.20%`, HMM-6 AP `85.96%`, ECE `27.13%`, EM |err| `36.2 pp`, FA/h `131.7 -> 254.6`
  - **3K all_postv1 (temp_scaled):** Clip AP `81.79%`, Raw ECE `11.47%`, EM |err| `30.2 pp`, FPR@0.5/EM `17.2/63.4%`
  - **3K mic1_temporal (temp_scaled):** Clip AP `80.84%`, Raw ECE `11.21%`, EM |err| `29.7 pp`, FPR@0.5/EM `20.2/64.5%`
  - **3K mic2_pdm_hardware (temp_scaled):** Clip AP `94.79%`, Raw ECE `16.79%`, EM |err| `21.4 pp`, FPR@0.5/EM `5.4/47.7%`
  - **3K loc345_unseen_sites (temp_scaled):** Clip AP `72.42%`, Raw ECE `17.16%`, EM |err| `33.5 pp`, FPR@0.5/EM `16.9/60.9%`
  - **3K unseen_airframes (temp_scaled):** Clip AP `64.91%`, Raw ECE `16.21%`, EM |err| `27.5 pp`, FPR@0.5/EM `17.2/53.4%`
  - **ESC-50 2% (temp_scaled):** AP `5.98%`, ECE `68.69% -> EM 81.94%`, EM share `83.9%` (|err| `81.9 pp`)
  - **US8K 0% (temp_scaled):** FPR@0.5 `91.73%` (`660.5` FA/h)
