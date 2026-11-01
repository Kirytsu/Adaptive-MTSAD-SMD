# CLAUDE.md

## Project

Research pipeline measuring whether streaming thresholds and test-time adaptation help each
other, for anomaly detection on SMD server telemetry. `README.md` has the research design,
the parameters and their sources; do not duplicate it here.

## Where truth lives

1. **`reference/`** — M2N2, CANDI, OmniAnomaly and telemanom, vendored read-only. The source of truth
   for every protocol question. Never edit; cite by file and line.
2. **The knowledge vault**, `~/Documents/KnowledgeVault/research/Dynamic AD/` — decisions
   with their rationale, the upstream parameter audit, the restructure plan, and tickets.
   Check it before proposing a design change; most have already been settled there.
3. **`README.md`** — the only Markdown in this repo. If something contradicts it, one of
   the two is wrong; find out which before writing code.

Claims about what a paper or reference implementation does must be checked against
`reference/` or the paper itself. A previous generation of documentation in this repo cited
files that never existed and reported results that were never produced, which is why it was
deleted.

## Running

```powershell
.\.venv\Scripts\Activate.ps1
python run_all.py                                          # the thesis run, configured by the variables in that file
python run.py                                              # one preset on the command line (uses configs/thesis.py)
python run.py --preset m2n2 --scenario s1,s3 --machine 3-4
python run.py --preset thesis --models lstm_ae,usad
```

Without activating the venv, call `.\.venv\Scripts\python.exe run.py ...`. The tests are plain
scripts (`python tests/<file>.py`); pytest is not installed. Verification is by running the
pipeline and reading `runs/[<run_group>/]<dataset>/<machine>/<model>/metrics.csv` plus the
artifact folders (`s1_q95`, `s2_m2n2_q95`, ...). Ad-hoc diagnostics live in `scratch/` and never become pipeline code.

## Conventions

- **Git tracks code only.** Work on a branch, never directly on `main`. `data/` and `runs/`
  are gitignored, so they have no rollback: copy before any destructive change to them and
  ask first. `reference/` holds local clones of the upstream repos and is gitignored, so it is never
  pushed; never edit it. The working tree is
  inside OneDrive. Check for junctions or symlinks before moving or deleting a directory —
  `data/SMD` was emptied once by a move elsewhere in the tree.
- **`data/` is the only dataset path.** Everything reads through `DATA_DIR`. The copies of
  SMD inside `reference/M2N2/data/` and `reference/OmniAnomaly/ServerMachineDataset/` are
  upstream repository content, verified byte-identical to `data/SMD`; they are never read by
  this project's code, including anything in `scratch/`.
- **One name per value.** Configuration is the typed `ExperimentConfig`; presets live beside
  it and CLI flags override through `dataclasses.replace`. No environment variables, no
  JSON, no runtime parameter dicts, and no second home for a value that the config already
  holds.
- **Artifact directories stay flat** (`<scenario>[_<adapter>]_<threshold>/` inside the model's folder, lowercased, e.g. `s2_m2n2_q95`) to avoid
  Windows `MAX_PATH` errors. The artifact directory is cleared before each write, so stale
  files cannot survive a rerun.
- **Logging** tees stdout to a UTF-8 file; terminal writes that cannot encode a character
  are degraded rather than raised, because Windows `cp1252` cannot represent `γ` or `σ`.

## Reproduction

The ports are checked against the CANDI paper's SMD tables (arXiv 2604.01845, Tables 1, 2, 7;
five machines, three alphas, Pretrained / M2N2 / CANDI), not against the M2N2 paper. The
preset is `tsad/configs/candi.py` (run it as any preset, `python run.py --preset
candi --machine 2-1 --scenario s1,s2`, with `--set candi.lr=...` for another machine's
tuned values); `scratch/repro/candi_check.py` and `m2n2_check.py` drive the whole grid through
the same config. Each run is placed by the pipeline under `runs/repro_candi/<group>/`
(`ExperimentConfig.run_group`), never in the thesis cells' paths. Check the pretrained backbone (S1)
before adaptation (S2): a miss at S1 carries into S2. AUROC and AUPRC decide; F1 is reported.
`alpha` is a percentile of the validation scores, not an anomaly ratio. The paper's numbers
and the decision are in the vault (`notes/candi-paper-smd-numbers-2026-10-11`,
`decisions/2026-09-23-reproduction-checks-verify-the-ports`). M2N2 as CANDI ran it is `TTAConfig(protocol="candi")`, run as a lr x gamma grid because the paper
does not name the winners.

## Current state

The restructure is done: the plan, its workstreams and their verification steps are in the
vault under `plan/` and `tickets/`. The reference audit of 2026-10-10 and its fixes are on the
wayfinder map `wayfinder/Fix the reference-audit divergences` in the same place (branch
`fix/audit-divergences`); its open tickets list what is left. Two things worth knowing before
touching code:

- The layout is a `tsad/` library and an `experiments/` package, with a one-way dependency
  rule: `experiments/` imports `tsad/`, never the reverse. Detectors are reached by name
  through `tsad/detectors/registry.py`. `run.py` is a thin entry point; argument parsing,
  preset/override resolution and the sweep loop live in `experiments/`.
- Some modules still diverge from their references on purpose or are not yet fixed, and
  the divergences are on the wayfinder map. Do not "fix" one from memory — read the ticket first.
