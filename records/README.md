# records/ — everything the paper will need

This folder is the study's lab notebook. Nothing in it is ever deleted or rewritten; wrong or failed runs
stay and get a note. When the paper is written, every table, number and decision comes from here.

| File | What it holds | Who writes it |
|---|---|---|
| `runs.csv` | one row per run: id, name, time, minutes, exit code, git commit, device, command, note | `scripts/record.py` |
| `runs/{date}_{time}_{name}/` | `meta.json` (command, commit, Python/torch/GPU, inputs), `log.txt` (all printed output), `files/` (small result files), `manifest.csv` (every output file with size and sha256) | `scripts/record.py` |
| `JOURNAL.md` | dated entries: what was run, what it showed, what is next | Claude, from the project thread |
| `DECISIONS.md` | every methodological decision, with the reason and the evidence | Claude, from the project thread |
| `FINDINGS.md` | facts about the data and results that belong in the paper | Claude, from the project thread |

Times are UTC. The study's working time zone is Asia/Dhaka (UTC+6).

## Where each kind of output lives

- **Small results** (JSON summaries, CSV tables, predictions under 5 MB, logs): here, in GitHub.
- **Large outputs** (checkpoints, feature caches, 16 kHz audio, big prediction files): in the Kaggle
  notebook's output. Click **Save Version → Quick Save** after a run so they are kept; `manifest.csv`
  lists each one with its checksum, so the paper can cite exactly which file was used.
- **Reusable large inputs** (16 kHz audio, weather.csv): saved as private Kaggle datasets
  (`aerosonicdb-wav16k`, `aerosonicdb-weather`), as the playbook says.

## Using it on Kaggle

```bash
# wrap any run: prints live and records at the same time
python scripts/record.py run --name ast_f1_s0 --collect /kaggle/working/runs/ast \
    --note "first real AST run" -- python scripts/train.py --variant ast --fold 1 --seed 0 ...
# send records/ to GitHub
python scripts/record.py push
```

`push` needs a GitHub token saved once as a Kaggle secret named `GITHUB_TOKEN`
(fine-grained token, only this repository, permission *Contents: read and write*; add it under
**Add-ons → Secrets** in the notebook). Without it nothing is lost: the run is still saved in
`/kaggle/working/MetaAST/records`, and pasting the output in the thread is enough for Claude to commit it.

## Duplicate result files (2026-12-09)
Before 2026-12-09 several runs wrote into one shared output folder, and each record copied the whole folder again (101 MB of
which 83 MB were repeats). `python scripts/record.py dedupe` removed the later copies; each manifest row now says
`same as <run_id>/<path>` for those. The first copy kept is the one from the run that produced the file. `record.py run`
now skips identical files automatically, stores sha256 fingerprints of input files (`meta.json` -> `inputs`), and lists changed
code files correctly (`dirty_files` used to lose the first letter of the first path).
