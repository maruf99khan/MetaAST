## Q1 Closer 3B Summary — `ft_efficientat` (T mean = 1.608)

- **v1.1.2 Env (raw):** AP `96.28 ± 1.19%`, HMM-6 AP `97.48%`, ECE `3.22%`, EM |err| `3.3 pp`, FA/h `14.2 -> 4.3`
  - **3K all_postv1 (raw):** Clip AP `97.30%`, Raw ECE `3.46%`, EM |err| `3.1 pp`, FPR@0.5/EM `7.9/8.5%`
  - **3K mic1_temporal (raw):** Clip AP `97.73%`, Raw ECE `3.61%`, EM |err| `3.8 pp`, FPR@0.5/EM `8.5/9.5%`
  - **3K mic2_pdm_hardware (raw):** Clip AP `96.84%`, Raw ECE `8.08%`, EM |err| `9.4 pp`, FPR@0.5/EM `5.5/6.4%`
  - **3K loc345_unseen_sites (raw):** Clip AP `96.16%`, Raw ECE `8.53%`, EM |err| `10.9 pp`, FPR@0.5/EM `7.0/6.5%`
  - **3K unseen_airframes (raw):** Clip AP `93.66%`, Raw ECE `4.94%`, EM |err| `3.2 pp`, FPR@0.5/EM `7.9/5.1%`
  - **ESC-50 2% (raw):** AP `20.38%`, ECE `43.00% -> EM 40.50%`, EM share `42.5%` (|err| `40.5 pp`)
  - **US8K 0% (raw):** FPR@0.5 `68.52%` (`493.3` FA/h)
- **v1.1.2 Env (temp_scaled):** AP `96.28 ± 1.19%`, HMM-6 AP `97.48%`, ECE `4.37%`, EM |err| `5.6 pp`, FA/h `14.2 -> 5.5`
  - **3K all_postv1 (temp_scaled):** Clip AP `97.05%`, Raw ECE `6.90%`, EM |err| `3.6 pp`, FPR@0.5/EM `7.9/9.2%`
  - **3K mic1_temporal (temp_scaled):** Clip AP `97.41%`, Raw ECE `6.72%`, EM |err| `3.6 pp`, FPR@0.5/EM `8.5/9.7%`
  - **3K mic2_pdm_hardware (temp_scaled):** Clip AP `97.27%`, Raw ECE `12.54%`, EM |err| `10.4 pp`, FPR@0.5/EM `5.5/9.4%`
  - **3K loc345_unseen_sites (temp_scaled):** Clip AP `95.69%`, Raw ECE `12.41%`, EM |err| `11.9 pp`, FPR@0.5/EM `7.0/7.8%`
  - **3K unseen_airframes (temp_scaled):** Clip AP `93.12%`, Raw ECE `8.68%`, EM |err| `4.3 pp`, FPR@0.5/EM `7.9/5.0%`
  - **ESC-50 2% (temp_scaled):** AP `20.38%`, ECE `44.07% -> EM 34.78%`, EM share `36.8%` (|err| `34.8 pp`)
  - **US8K 0% (temp_scaled):** FPR@0.5 `68.52%` (`493.3` FA/h)
