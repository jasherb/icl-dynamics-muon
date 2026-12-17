# Muon × ICL transience: code for the course-project report

Code for the COMS 4776 (Fall 2026) project report *Does the Optimizer Decide Whether In-Context
Learning Survives?* It is a fork of [aadityasingh/icl-dynamics](https://github.com/aadityasingh/icl-dynamics)
(Singh et al., 2025; upstream commit `85b895c`). The report crosses the optimizer of the attention
matrices with the optimizer of the readout matrix `W_U`, each either Adam or RMS-matched Muon.
The four conditions are AA, AM, MA and MM: the first letter is the attention optimizer, the
second the readout optimizer.

Everything outside `muon_icl/`, `tests/` and the files listed under "What was changed" is the
upstream code, unchanged. The helper scripts for the particular machines the runs used are left
out.

## Experiment names: report vs. code

The report describes its experiments by section. The code, the run names and the files in
`results/` use the names below.

| Report | Code (`sweep.py`) | Run-name prefix | Runs |
|---|---|---|---|
| Main 2×2, 4 learning rates (Sec. 4.1) | `E0`, `pilot`, `pilot_hi`, `E1`, `E1hi`, `E1x` | `E1_` | 56 |
| Norm penalty, AA and MM (Sec. 4.3) | `E3` | `E3_` | 12 |
| Zipf classes, 2×2 (Sec. 4.2) | `E4` (AA, MM), `E4x` (AM, MA) | `E4_…_lr1e-4_` | 12 |
| Zipf at a lower rate, AA and AM (Appendix B) | `E4lr` | `E4_…_lr3e-5_` | 6 |

`E0`, `pilot` and `pilot_hi` are subsets of the main experiment that were run first (the baseline at the upstream
learning rate, then seed 0 of the grid). `E5` (an SGD control) is defined but was not run.

## What was changed in the codebase

| File | Change |
|---|---|
| `muon_opt.py` (new) | Muon (Newton–Schulz, Nesterov momentum, RMS-matched scale 0.2·√max(m,n)), routed per parameter group: attention (Q, K, V as 3 blocks, and O) and/or the readout `W_U`. Everything else uses `optax.adam`, identical to the baseline. This is Algorithm 1 of the report. |
| `project_metrics.py` (new) | Online mechanism metrics: induction strength on `flip_icl` and `icl` data, and the Frobenius norm, spectral norm and stable rank of every weight matrix. |
| `preempt.py` (new) | Preemption-safe resume: a run can be stopped and restarted with a bitwise-identical result. |
| `main_utils.py` | New flags: `--optimizer muon_routed`, `--muon_attn`, `--muon_readout`, `--muon_*`, `--log_means_only`, `--log_mech`, `--early_stop_*`. |
| `main.py` | Passes the model to the optimizer factory; adds means-only and mechanism logging, early stopping, resume, and `--steps_per_call` (several training steps per compiled call). Without the new flags the behaviour is unchanged. |
| `samplers.py` | The burst sampler builds its class mask with `one_hot` instead of indexing an identity matrix (same values, faster with 12,800 classes). |
| `tests/` (new) | 39 tests. They include **bitwise equality** of `muon_routed` with both flags off against the original `adam` path, end to end, and bitwise-identical resume. |
| `muon_icl/extract_omniglot_features.py` | A faster re-implementation of `omni_features_extract.py` with the same output layout. |
| `muon_icl/sweep.py` | Defines every experiment and runs N jobs at a time. Re-running skips finished runs. |
| `muon_icl/analyze.py` | Transience metrics per run (A*, t*, t_on, τ, t_flip, losses), `runs.csv`, `summary.txt`. |
| `muon_icl/report_figs.py` | Report figures 2, 3, 5, 6, 7 and `stats_2x2.txt` (Table 2 and every 2×2 statistic in the text). |
| `muon_icl/eval_per_class.py`, `muon_icl/plot_per_class.py` | Per-class accuracy of saved checkpoints over all 12,800 training classes, and report figure 4. |

## Setup

```bash
python3.11 -m venv ~/icl-venv && source ~/icl-venv/bin/activate
pip install "jax[cuda12]==0.4.26" "equinox==0.11.4" "optax==0.2.2" "numpy==1.26.4" "scipy<1.14" \
    h5py "nptyping==2.5.0" matplotlib tqdm pytest
# CPU only (enough for the tests and the analysis scripts): use "jax==0.4.26" instead.
python -m pytest -q tests          # from the repo root: 39 passed, about 2 minutes on CPU
```

**Data.** The model reads ResNet-18 features of augmented Omniglot (two files, about 600 MB).
Extracting them needs `torch` and `torchvision` and downloads Omniglot on first use:

```bash
python muon_icl/extract_omniglot_features.py --raw_dir RAW --out_dir DATA     # about 15 minutes
```

## Reproducing the runs

Run every command from the repo root. Without `--run`, `sweep.py` only prints the plan.

```bash
export DATA=...  RUNS=...
COMMON="--data_dir $DATA --runs_dir $RUNS --steps_per_call 125 --dense_evals 400 --run --jobs 4"

python muon_icl/sweep.py eval  --data_dir $DATA --runs_dir $RUNS --run     # evaluator data, ~1 min
python muon_icl/sweep.py smoke --data_dir $DATA --runs_dir $RUNS --run     # 4 short runs, checks the setup

# main experiment (56 runs)
python muon_icl/sweep.py E0 pilot pilot_hi E1 E1hi E1x --tuned_lr 1e-4 --skip_lr 3e-6 $COMMON
# norm penalty (12 runs) and Zipf classes (12 runs)
python muon_icl/sweep.py E3 E4 E4x --tuned_lr 1e-4 $COMMON
# Zipf classes at a lower rate (6 runs)
python muon_icl/sweep.py E4lr $COMMON
```

- `--skip_lr 3e-6`: this rate was dropped (the loss was still about 5 after 10M sequences).
- `--dense_evals 400`: the usual evaluation spacing for the first 400 evaluations, then every
  100k sequences. Evaluations use their own random keys, so training does not depend on it.
- `--steps_per_call 125`: 125 training steps per compiled call. On CPU this is bitwise equal to
  the per-step loop; on a GPU it is equal up to float32 rounding.
- Each run needs about 3 GB of RAM. A run stops early once held-out ICL has stayed below half
  its peak for 8M sequences, or at 64M sequences.
- Compute used: up to six runs at a time on one NVIDIA L4, 1–4.5 hours per 64M-sequence run;
  the six lower-rate runs on an RTX 4060 Laptop GPU.
- **Sharing a GPU.** `--control_file F` makes the launcher read the number of jobs allowed from
  `F` every 10 s. Jobs above the limit get SIGTERM, write a resume file and return to the queue.

## Reproducing the figures and statistics

```bash
python muon_icl/analyze.py --runs_dir $RUNS --prefix E1_ E3_ E4_          # runs.csv, summary.txt
python muon_icl/report_figs.py --runs_dir $RUNS --out_dir OUT             # ~15 s, reads logs only

# report figure 4 (needs the checkpoints, JAX and the features)
python muon_icl/eval_per_class.py --ckpt_root $RUNS --out_dir PC --runs E4_AA_lr1e-4_zipf1_s0 ...
python muon_icl/plot_per_class.py --in_dir PC --out_dir OUT                 # add --lr_tag 3e-5 for the lower rate
```

The file names keep an earlier numbering of the figures. Fig. 1 of the report (the overview
diagram) is drawn in the report's LaTeX source.

| Report | Script output | Copy in `results/figures/` |
|---|---|---|
| Fig. 2, strategy curves | `fig1_strategy` | `fig1_strategy` |
| Fig. 3, Zipf 2×2 | `fig5_zipf` | `fig3_zipf` |
| Fig. 4, per-class accuracy | `per_class` | `fig4_per_class` |
| Fig. 5, diagnostics and norm penalty | `fig4_mechanism` | `fig2_mechanism` |
| Fig. 6 (Appendix A), all four learning rates | `fig3_phase` | `figA_phase` |
| Fig. 7 (Appendix B), Zipf at a lower rate | `fig6_e4lr` | `figB_e4lr` |
| Table 2 and the 2×2 statistics | `stats_2x2.txt` | `results/stats_2x2.txt` |

## `results/`: what the report's numbers come from

The raw run logs (about 230 MB), the checkpoints (about 5 GB) and the feature files are not
included. `results/` holds everything derived from them that the report uses:

- `figures/`: the report's figures (PDF and PNG), plus `per_class_lr3e-5` (the per-class figure
  for the lower rate; the report gives its numbers in Appendix B).
- `data/`: the plotted values behind each figure, and `all_runs.csv` with one row per run and
  every transience metric (88 rows: the 86 runs of the report and two partial runs at 3e-6,
  which are unused).
- `stats_2x2.txt`: main effects, interactions, Holm correction and Fisher's combination across
  learning rates.
- `per_class_summary.txt` (learning rate 1e-4), `per_class_summary_lr3e-5.txt` (the lower rate) and
  `run_summary.txt` (per-condition means).

Running `report_figs.py` on the original logs reproduces `stats_2x2.txt` and the five figure
CSVs byte for byte.
