"""Report figures 1 and 3 and the 2x2 statistics, from the run logs (light; runs on the Mac).

Reads log.h5 + config.json of the E1 runs (uniform classes, no penalty) with analyze.py's
loaders; no checkpoints are needed. Interrupted runs (the two partial lr 3e-6 runs) are left out.

Outputs in --out_dir:
  fig1_strategy.png/.pdf  lr 1e-4: held-out ICL, flip and CIWL accuracy for the four
                          conditions, mean and 95% bootstrap CI over seeds, against sequences
                          seen (top row) and training loss (bottom row)
  fig1_curves.csv         the plotted values
  fig3_phase.png/.pdf     condition x lr heatmaps of the transience metrics (seed means)
  fig3_phase.csv          the plotted values
  fig4_mechanism.png/.pdf (a) the 2x2 at lr 1e-4: induction strength, ||W_U||_F, W_U stable
                          rank; (b) AA and MM without and with a norm penalty of 1e-4 (E3)
  fig5_zipf.png/.pdf      Zipf classes (E4), the 2x2: loss, flip, W_U stable rank, ||W_U||_F
  fig4_curves.csv, fig5_curves.csv   the plotted values (mean, min, max over seeds)
  fig6_e4lr.png/.pdf      E4lr check: AA and AM under Zipf at lr 1e-4 vs 3e-5, one line per seed:
                          loss, W_U stable rank, ||W_U||_F (values in fig6_curves.csv)
  stats_2x2.txt          per lr: cell means, the two main effects (exact permutation test),
                          the interaction (nested-model F test and Freedman-Lane permutation
                          test), Holm-adjusted p values; then each effect across lrs

Bottom row of figure 1: each run's accuracy at the first eval where its training loss is at or
below the level on the x axis (first passage), so runs are compared at equal loss, not equal
time. Columns end where every seed has data (the shortest run, or the highest final loss).

Usage, from the repo root:
  python muon_icl/report_figs.py --runs_dir RUNS --out_dir OUT
"""
import argparse
import glob
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402

CONDS = ['AA', 'AM', 'MA', 'MM']
COLORS = analyze.COLORS
MARKERS = {'AA': 'o', 'AM': 's', 'MA': '^', 'MM': 'D'}
LRS = [1e-5, 3e-5, 1e-4, 3e-4]
TUNED_LR = 1e-4
# (key, label, scale): scale divides the value (sequences -> millions)
METRICS = [
    ('t_on', 'ICL onset t_on (M)', 1e6),
    ('t_star', 'ICL peak time t* (M)', 1e6),
    ('A_star', 'peak ICL A*', 1),
    ('tau', 'ICL half-life tau (M)', 1e6),
    ('t_flip', 'switch time t_flip (M)', 1e6),
    ('loss_at_t_flip', 'loss at the switch', 1),
    ('loss_at_t_on', 'loss at ICL onset', 1),  # speed-confound control (design section 6)
    ('loss_10M', 'training loss at 10M', 1),
]
# Sequential blue ramp, steps 100-700 (dataviz reference palette)
BLUE = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5',
        '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b']
INK, INK2, MUTED, GRID, CHANCE_COL = '#0b0b0b', '#52514e', '#898781', '#ebeae6', '#8a8984'


# ---------------------------------------------------------------- data

def load(runs_dir, prefix='E1_'):
  """Finished runs whose name starts with `prefix`, each with its analyze.summarize row."""
  runs = []
  for d in sorted(glob.glob(os.path.join(runs_dir, prefix + '*'))):
    if not os.path.exists(os.path.join(d, 'log.h5')):
      continue
    r = analyze.load_run(d)
    if r is None or (prefix == 'E1_' and (r['wd'] or r['zipf'])):
      continue
    row = analyze.summarize(r)
    # Fixed-length comparison: early-stopped runs end at different lengths, but all pass 10M.
    row['loss_10M'] = float(np.interp(10e6, r['t'], r['loss'])) if r['t'][-1] >= 10e6 else np.nan
    r['row'] = row
    runs.append(r)
  return runs


def cell_values(runs, lr, key, scale):
  """{cond: finite values of `key` over seeds at this lr}."""
  out = {}
  for c in CONDS:
    v = [r['row'].get(key, np.nan) / scale for r in runs if r['lr'] == lr and r['cond'] == c]
    out[c] = [x for x in v if np.isfinite(x)]
  return out


def n_seeds(runs, lr, c):
  return sum(r['lr'] == lr and r['cond'] == c for r in runs)


# ---------------------------------------------------------------- statistics

def perm_test(a, b):
  """Exact two-sided permutation test for a difference in means (all splits enumerated)."""
  a, b = np.asarray(a, float), np.asarray(b, float)
  pooled = np.concatenate([a, b])
  n, k = len(pooled), len(a)
  obs = abs(a.mean() - b.mean())
  idx = np.array(list(itertools.combinations(range(n), k)))
  s = pooled[idx].sum(1)
  diff = np.abs(s / k - (pooled.sum() - s) / (n - k))
  return float(np.mean(diff >= obs - 1e-12))


def interaction_test(cells, n_perm=20000, seed=0):
  """Attention x readout interaction.

  Returns (contrast, p_F, p_perm): contrast = (MM - MA) - (AM - AA) in cell means; p_F from the
  nested-model F test (additive vs full 2x2 model; valid for unequal cell sizes); p_perm from
  the Freedman-Lane test (permute the residuals of the additive model, refit, recompute F).
  """
  from scipy import stats
  y, att, rd = [], [], []
  for c in CONDS:
    for v in cells[c]:
      y.append(v)
      att.append(c[0] == 'M')
      rd.append(c[1] == 'M')
  y, att, rd = np.array(y), np.array(att, float), np.array(rd, float)
  n = len(y)
  xa = np.column_stack([np.ones(n), att, rd])
  xf = np.column_stack([xa, att * rd])
  ma = np.eye(n) - xa @ np.linalg.pinv(xa)  # residual makers
  mf = np.eye(n) - xf @ np.linalg.pinv(xf)

  def f_stat(ys):  # ys: [..., n]
    ra, rf = ys @ ma.T, ys @ mf.T
    rss_a, rss_f = (ra * ra).sum(-1), (rf * rf).sum(-1)
    return (rss_a - rss_f) / (rss_f / (n - 4))

  f_obs = f_stat(y)
  p_f = float(stats.f.sf(f_obs, 1, n - 4))
  res = ma @ y
  fit = y - res
  rng = np.random.default_rng(seed)
  perms = np.array([rng.permutation(n) for _ in range(n_perm)])
  f_null = f_stat(fit[None, :] + res[perms])
  p_perm = float((1 + np.sum(f_null >= f_obs - 1e-12)) / (1 + n_perm))
  m = {c: np.mean(cells[c]) for c in CONDS}
  return (m['MM'] - m['MA']) - (m['AM'] - m['AA']), p_f, p_perm


def holm(ps):
  """Holm step-down adjusted p values (NaN entries stay NaN and are not counted)."""
  ps = np.asarray(ps, float)
  ok = np.flatnonzero(np.isfinite(ps))
  adj = np.full(len(ps), np.nan)
  running = 0.0
  for rank, i in enumerate(ok[np.argsort(ps[ok])]):
    running = max(running, (len(ok) - rank) * ps[i])
    adj[i] = min(1.0, running)
  return adj


def fmt(p):
  """p value in a 6-character column."""
  if not np.isfinite(p):
    return '   nan'
  return f'{p:6.0e}' if p < 0.001 else f'{p:6.3f}'


def stats_report(runs):
  lines = [
      'Muon x ICL: 2x2 statistics on E1 (uniform classes, no penalty), from report_figs.py.',
      'Main effects: exact two-sided permutation test of the pooled means, e.g. readout Muon',
      '(AM+MM) vs readout Adam (AA+MA). Interaction: contrast (MM-MA)-(AM-AA); p_F = nested-model',
      'F test, p_perm = Freedman-Lane permutation test (20000 permutations). Holm = Holm-adjusted',
      f'p over the {3 * len(METRICS)} tests ({len(METRICS)} metrics x 3 effects) at that lr, using p_perm '
      'for the interaction.',
      'Runs without a value are left out (t_flip: no clear ICL phase on flip data); n is shown.',
      'Times in millions of sequences. The lr 3e-6 runs are partial and left out.', '']
  effects = {}  # (metric, effect) -> [(lr, diff, p)]
  for lr in LRS:
    ns = ', '.join(f'{c} {n_seeds(runs, lr, c)}' for c in CONDS)
    lines += [f'=== lr {lr:.0e}  (seeds per cell: {ns}) ===',
              f'{"metric":24s} {"AA":>7s} {"AM":>7s} {"MA":>7s} {"MM":>7s} | '
              f'{"readout M-A":>11s} {"p":>6s} {"Holm":>6s} | {"attn M-A":>9s} {"p":>6s} {"Holm":>6s} | '
              f'{"interact.":>9s} {"p_F":>6s} {"p_perm":>6s} {"Holm":>6s}']
    rows, ps = [], []
    for key, label, scale in METRICS:
      cells = cell_values(runs, lr, key, scale)
      ro_m, ro_a = cells['AM'] + cells['MM'], cells['AA'] + cells['MA']
      at_m, at_a = cells['MA'] + cells['MM'], cells['AA'] + cells['AM']
      d_ro, p_ro = np.mean(ro_m) - np.mean(ro_a), perm_test(ro_m, ro_a)
      d_at, p_at = np.mean(at_m) - np.mean(at_a), perm_test(at_m, at_a)
      d_ix, pf_ix, pp_ix = interaction_test(cells)
      rows.append((key, label, cells, d_ro, p_ro, d_at, p_at, d_ix, pf_ix, pp_ix))
      ps += [p_ro, p_at, pp_ix]
      effects.setdefault((label, 'readout Muon - Adam'), []).append((lr, d_ro, p_ro))
      effects.setdefault((label, 'attention Muon - Adam'), []).append((lr, d_at, p_at))
      effects.setdefault((label, 'interaction (MM-MA)-(AM-AA)'), []).append((lr, d_ix, pp_ix))
    adj = holm(ps).reshape(-1, 3)
    for (key, label, cells, d_ro, p_ro, d_at, p_at, d_ix, pf_ix, pp_ix), h in zip(rows, adj):
      means = ' '.join(f'{np.mean(cells[c]):7.3f}' if cells[c] else '    nan' for c in CONDS)
      short = [c for c in CONDS if len(cells[c]) < n_seeds(runs, lr, c)]
      note = ('  n: ' + ', '.join(f'{c} {len(cells[c])}' for c in short)) if short else ''
      lines.append(f'{label:24s} {means} | {d_ro:+11.3f} {fmt(p_ro)} {fmt(h[0])} | {d_at:+9.3f} {fmt(p_at)} '
                   f'{fmt(h[1])} | {d_ix:+9.3f} {fmt(pf_ix)} {fmt(pp_ix)} {fmt(h[2])}{note}')
    lines.append('')
  # Runs at different lrs are independent, so per-lr p values can be combined (Fisher's method).
  # Fisher ignores the sign, so the number of lrs with a negative difference is shown too.
  from scipy import stats
  lines += ['=== Each effect across learning rates: difference (raw p); combined over the 4 lrs ===',
            "fisher = Fisher's combined p of the 4 per-lr p values (independent runs); Holm over the",
            f'{3 * len(METRICS)} combined tests; sign = lrs with a negative difference (Muon lower/earlier), '
            'of 4.']
  keys = list(effects)
  comb = [stats.combine_pvalues([p for _, _, p in effects[k]], method='fisher')[1] for k in keys]
  for k, pc, h in zip(keys, comb, holm(comb)):
    label, eff = k
    vals = effects[k]
    neg = sum(d < 0 for _, d, _ in vals)
    lines.append(f'{label:24s} {eff:28s} ' + '  '.join(f'{lr:.0e}: {d:+.3f} ({fmt(p).strip()})' for lr, d, p in vals)
                 + f'  | fisher {fmt(pc).strip()}, Holm {fmt(h).strip()}, sign {neg}/4')
  return '\n'.join(lines)


# ---------------------------------------------------------------- figure 1

def boot_band(m, n_boot=4000, seed=0):
  """Mean and 95% percentile bootstrap CI over rows (seeds) of m [n, grid]."""
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, m.shape[0], (n_boot, m.shape[0]))
  means = m[idx].mean(1)
  return m.mean(0), np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def first_passage(loss, curve, levels):
  """curve at the first eval where loss <= level, for each level (NaN if never reached)."""
  lo = np.where(np.isfinite(loss), loss, np.inf)
  hit = lo[None, :] <= levels[:, None]
  out = curve[hit.argmax(1)].astype(float)
  out[~hit.any(1)] = np.nan
  return out


def style(plt):
  plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
                       'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 7,
                       'axes.spines.top': False, 'axes.spines.right': False,
                       'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'axes.titlecolor': INK,
                       'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6,
                       'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                       'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})


def fig_strategy(runs, out_dir, lr=TUNED_LR):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch
  from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
  style(plt)

  sel = {c: [r for r in runs if r['lr'] == lr and r['cond'] == c] for c in CONDS}
  every = [r for v in sel.values() for r in v]
  t_max = min(r['t'][-1] for r in every)
  tg = np.logspace(5, np.log10(t_max), 200)
  l_min = max(np.nanmin(r['loss']) for r in every)
  # ICL appears between loss ~5 and ~0.9 at this lr; start at 8 so every curve starts at chance
  lg = np.logspace(np.log10(8.0), np.log10(l_min * 1.02), 200)
  metrics = [('icl_ic', 'held-out ICL (new labels)', True),
             ('flip_ic', 'flip test (1 = ICL, 0 = CIWL)', True),
             ('iwl_copy_avail', 'CIWL (label also in context)', False)]

  fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.5), sharey=True)
  csv = ['axis,metric,cond,n_seeds,x,mean,ci_lo,ci_hi']
  for row, (axis, grid) in enumerate([('sequences', tg), ('loss', lg)]):
    for col, (key, title, chance) in enumerate(metrics):
      ax = axes[row, col]
      if chance:
        ax.axhline(0.5, color=CHANCE_COL, lw=0.7, ls=(0, (3, 2)), zorder=1)
      for j, c in enumerate(CONDS):
        if axis == 'sequences':
          m = np.array([np.interp(grid, r['t'], r['curves'][key]) for r in sel[c]])
          x = grid / 1e6
        else:
          m = np.array([first_passage(r['loss'], r['curves'][key], grid) for r in sel[c]])
          x = grid
        mean, lo, hi = boot_band(m)
        ax.fill_between(x, lo, hi, color=COLORS[c], alpha=0.18, lw=0, zorder=2)
        ax.plot(x, mean, color=COLORS[c], lw=1.2, zorder=3, marker=MARKERS[c], ms=3.2,
                markevery=(8 + 6 * j, 30), markeredgecolor='white', markeredgewidth=0.5)
        csv += [f'{axis},{key},{c},{len(m)},{xx:.6g},{a:.4f},{b:.4f},{d:.4f}'
                for xx, a, b, d in zip(x, mean, lo, hi)]
      ax.set_xscale('log')
      ax.set_ylim(-0.02, 1.02)
      ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
      ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
      if axis == 'sequences':
        ax.set_xlim(x[0], x[-1])
        ticks = [t for t in [0.1, 0.3, 1, 3, 10] if x[0] <= t <= x[-1]]
        ax.set_xlabel('sequences seen (M)')
      else:
        ax.set_xlim(x[0], x[-1])  # 8 -> lowest loss; decreasing to the right
        ticks = [t for t in [5, 1, 0.3, 0.1, 0.03] if x[-1] <= t <= x[0]]
        ax.set_xlabel('training loss (decreasing →)')
      ax.xaxis.set_major_locator(FixedLocator(ticks))
      ax.xaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in ticks]))
      ax.xaxis.set_minor_locator(NullLocator())
      if row == 0:
        ax.set_title(title, loc='left')
    axes[row, 0].set_ylabel('accuracy')
  n = {c: len(sel[c]) for c in CONDS}
  handles = [Line2D([], [], color=COLORS[c], lw=1.2, marker=MARKERS[c], ms=3.5, markeredgecolor='white',
                    markeredgewidth=0.5, label=f'{c} (n={n[c]})') for c in CONDS]
  handles += [Patch(color=INK2, alpha=0.18, lw=0, label='95% bootstrap CI'),
              Line2D([], [], color=CHANCE_COL, lw=0.7, ls=(0, (3, 2)), label='chance')]
  fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
             handlelength=1.8, columnspacing=1.0)
  fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.8, w_pad=0.6)
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(out_dir, f'fig1_strategy.{ext}'), dpi=300)
  plt.close(fig)
  with open(os.path.join(out_dir, 'fig1_curves.csv'), 'w') as f:
    f.write('\n'.join(csv) + '\n')
  return t_max, l_min


# ---------------------------------------------------------------- figure 3

def fmt_cell(v, kind):
  if kind == 'acc':
    return f'{v:.3f}'
  if kind == 'loss':
    return f'{v:.3f}'
  return f'{v:.2f}' if v < 1 else (f'{v:.1f}' if v < 10 else f'{v:.0f}')


def fig_phase(runs, out_dir):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgb
  style(plt)
  cmap = LinearSegmentedColormap.from_list('seq_blue', BLUE)
  panels = [('A_star', 'peak ICL  A*', 1, 'acc'),
            ('t_on', 'ICL onset  t_on (M)', 1e6, 'time'),
            ('t_star', 'ICL peak time  t* (M)', 1e6, 'time'),
            ('tau', 'ICL half-life  τ (M)', 1e6, 'time'),
            ('t_flip', 'switch to CIWL  t_flip (M)', 1e6, 'time'),
            ('loss_at_t_flip', 'training loss at the switch', 1, 'loss')]

  def lum(rgb):
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

  fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.3))
  csv = ['metric,cond,lr,n,n_seeds,mean']
  for ax, (key, title, scale, kind) in zip(axes.flat, panels):
    grid = np.full((len(CONDS), len(LRS)), np.nan)
    count = np.zeros_like(grid, dtype=int)
    for i, c in enumerate(CONDS):
      for j, lr in enumerate(LRS):
        v = cell_values(runs, lr, key, scale)[c]
        count[i, j] = len(v)
        if v:
          grid[i, j] = np.mean(v)
        csv.append(f'{key},{c},{lr:g},{len(v)},{n_seeds(runs, lr, c)},{grid[i, j]:.5g}')
    vals = grid[np.isfinite(grid)]
    norm = LogNorm(vals.min(), vals.max()) if kind == 'time' else Normalize(vals.min(), vals.max())
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, aspect='auto')
    for i, c in enumerate(CONDS):
      for j, lr in enumerate(LRS):
        v = grid[i, j]
        if not np.isfinite(v):
          ax.text(j, i, '–', ha='center', va='center', color=MUTED)
          continue
        color = 'white' if lum(to_rgb(cmap(norm(v)))) < 0.22 else INK
        short = count[i, j] < n_seeds(runs, lr, c)
        ax.text(j, i - (0.12 if short else 0), fmt_cell(v, kind), ha='center', va='center',
                color=color, fontsize=6.5)
        if short:
          ax.text(j, i + 0.25, f'n={count[i, j]}', ha='center', va='center', color=color, fontsize=5)
    ax.set_xticks(range(len(LRS)))
    ax.set_xticklabels([f'{lr:.0e}'.replace('e-0', 'e-') for lr in LRS])
    for lab, lr in zip(ax.get_xticklabels(), LRS):
      if lr == TUNED_LR:
        lab.set_fontweight('bold')
    ax.set_yticks(range(len(CONDS)))
    ax.set_yticklabels(CONDS)
    ax.tick_params(length=0)
    for s in ax.spines.values():
      s.set_visible(False)
    ax.set_title(title, loc='left')
  for ax in axes[1]:
    ax.set_xlabel('learning rate')
  fig.tight_layout(h_pad=1.0, w_pad=0.8)
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(out_dir, f'fig3_phase.{ext}'), dpi=300)
  plt.close(fig)
  with open(os.path.join(out_dir, 'fig3_phase.csv'), 'w') as f:
    f.write('\n'.join(csv) + '\n')


# ---------------------------------------------------------------- figures 4 and 5

T_GRID = np.logspace(5, np.log10(64e6), 260)  # 0.1M to the 64M cap
WU_NORM = r'$\Vert W_U \Vert_F$'
WU_SRANK = r'stable rank of $W_U$'
LS_PENALTY = (0, (4, 1.6))  # dashed: run with the explicit norm penalty (lambda * sum ||W||_F, unsquared)


def induction(r):
  return r['mech']['mech/flip_icl/l2_ind'].max(1)  # strongest layer-2 head


def series(r, key):
  if key == 'induction':
    return induction(r)
  if key == 'loss':
    return r['loss']
  if key.startswith('w:'):
    return r['weights'][key[2:]]
  return r['curves'][key]


def range_line(ax, group, key, color, marker, j, ls='-', hollow=False, csv=None, tag=''):
  """Mean over seeds and min-max band, up to the end of the group's shortest run.

  Early stopping ends runs whose ICL fades soonest, so dropping finished seeds from the mean
  would bias it; the line stops instead.
  """
  t_end = min(r['t'][-1] for r in group)
  tg = T_GRID[T_GRID <= t_end]
  m = np.array([np.interp(tg, r['t'], series(r, key)) for r in group])
  mean, lo, hi = m.mean(0), m.min(0), m.max(0)
  x = tg / 1e6
  ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0, zorder=2)
  ax.plot(x, mean, color=color, lw=1.2, ls=ls, zorder=3, marker=marker, ms=3.2,
          markevery=(10 + 7 * j, 34), markeredgecolor=color if hollow else 'white',
          markerfacecolor='white' if hollow else color, markeredgewidth=0.7 if hollow else 0.5)
  if csv is not None:
    csv += [f'{tag},{key},{len(group)},{xx:.6g},{a:.5g},{b:.5g},{d:.5g}' for xx, a, b, d in zip(x, mean, lo, hi)]


def seq_axis(ax, xlabel=True):
  from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
  ax.set_xscale('log')
  ax.set_xlim(0.1, 64)
  ticks = [0.1, 1, 10, 64]
  ax.xaxis.set_major_locator(FixedLocator(ticks))
  ax.xaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in ticks]))
  ax.xaxis.set_minor_locator(NullLocator())
  if xlabel:
    ax.set_xlabel('sequences seen (M)')


def fig_mechanism(e1, e3, out_dir, lr=TUNED_LR):
  """(a) the 2x2 at lr 1e-4: induction strength, ||W_U||_F, W_U stable rank.
  (b) AA and MM with and without a norm penalty of 1e-4 (E3): held-out ICL, flip, ||W_U||_F."""
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch
  style(plt)
  fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.7))
  csv = ['group,metric,n_seeds,sequences_M,mean,min,max']
  plain = {c: [r for r in e1 if r['lr'] == lr and r['cond'] == c] for c in CONDS}
  top = [('induction', 'induction strength (flip data)'), ('w:unembed/fro', WU_NORM),
         ('w:unembed/srank', WU_SRANK)]
  for ax, (key, title) in zip(axes[0], top):
    for j, c in enumerate(CONDS):
      range_line(ax, plain[c], key, COLORS[c], MARKERS[c], j, csv=csv, tag=c)
    ax.set_title(title, loc='left')
    seq_axis(ax, xlabel=False)
  axes[0, 0].axhline(0, color=CHANCE_COL, lw=0.7, ls=(0, (3, 2)), zorder=1)
  pen = 1e-4
  pen_s = f'{pen:.0e}'.replace('e-0', 'e-')
  e3sel = {c: [r for r in e3 if r['cond'] == c and r['lr'] == lr and r['wd'] == pen] for c in ('AA', 'MM')}
  bottom = [('icl_ic', 'held-out ICL (new labels)'), ('flip_ic', 'flip test (1 = ICL, 0 = CIWL)'),
            ('w:unembed/fro', WU_NORM)]
  for ax, (key, title) in zip(axes[1], bottom):
    for j, c in enumerate(('AA', 'MM')):
      range_line(ax, plain[c], key, COLORS[c], MARKERS[c], 2 * j, csv=csv, tag=c)
      range_line(ax, e3sel[c], key, COLORS[c], MARKERS[c], 2 * j + 1, ls=LS_PENALTY, hollow=True,
                 csv=csv, tag=f'{c}+L2 {pen:g}')
    if key != 'w:unembed/fro':
      ax.axhline(0.5, color=CHANCE_COL, lw=0.7, ls=(0, (3, 2)), zorder=1)
      ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, loc='left')
    seq_axis(ax)
  for ax in axes.flat:
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
  n = {c: len(plain[c]) for c in CONDS}
  handles = [Line2D([], [], color=COLORS[c], lw=1.2, marker=MARKERS[c], ms=3.5, markeredgecolor='white',
                    markeredgewidth=0.5, label=f'{c} (n={n[c]})') for c in CONDS]
  handles += [Line2D([], [], color=INK2, lw=1.2, ls=LS_PENALTY, marker='o', ms=3.5, markerfacecolor='white',
                     markeredgewidth=0.7, label=f'+ penalty {pen_s} (n=3)'),
              Patch(color=INK2, alpha=0.15, lw=0, label='range over seeds')]
  fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
             handlelength=2.2, columnspacing=0.9)
  fig.tight_layout(rect=(0, 0, 1, 0.90), h_pad=3.0, w_pad=0.6)
  # row labels, anchored to the left panel of each row (after tight_layout, which ignores them)
  for ax, text in [(axes[0, 0], '(a) the 2×2 at lr 1e-4, uniform classes'),
                   (axes[1, 0], f'(b) AA and MM without and with a norm penalty of {pen_s} (dashed)')]:
    ax.text(-0.3, 1.24, text, transform=ax.transAxes, fontsize=7, fontweight='bold', color=INK)
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(out_dir, f'fig4_mechanism.{ext}'), dpi=300)
  plt.close(fig)
  with open(os.path.join(out_dir, 'fig4_curves.csv'), 'w') as f:
    f.write('\n'.join(csv) + '\n')


def fig_zipf(e4, out_dir, lr=TUNED_LR):
  """Zipf-skewed classes (E4), the 2x2 at lr 1e-4: loss, flip, W_U stable rank (one row).

  ||W_U||_F is still written to the CSV (not plotted) so the text can quote it.
  Only runs at `lr` are used: E4_ also holds the E4lr check at other learning rates.
  """
  e4 = [r for r in e4 if r['lr'] == lr]
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.ticker import FuncFormatter
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch
  style(plt)
  fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.05))
  csv = ['group,metric,n_seeds,sequences_M,mean,min,max']
  sel = {c: [r for r in e4 if r['cond'] == c] for c in CONDS}
  panels = [('loss', 'training loss', True), ('flip_ic', 'flip test (1 = ICL, 0 = CIWL)', False),
            ('w:unembed/srank', WU_SRANK, True)]
  # Norm: CSV only (the text quotes its dip and regrowth).
  _, ax_tmp = plt.subplots()
  for j, c in enumerate(CONDS):
    range_line(ax_tmp, sel[c], 'w:unembed/fro', COLORS[c], MARKERS[c], j, csv=csv, tag=c)
  plt.close(_)
  for ax, (key, title, logy) in zip(axes.flat, panels):
    for j, c in enumerate(CONDS):
      range_line(ax, sel[c], key, COLORS[c], MARKERS[c], j, csv=csv, tag=c)
    if logy:
      ax.set_yscale('log')
      ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    if key == 'flip_ic':
      ax.axhline(0.5, color=CHANCE_COL, lw=0.7, ls=(0, (3, 2)), zorder=1)
      ax.set_ylim(-0.02, 1.02)
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0, which='major')
    ax.set_title(title, loc='left')
    seq_axis(ax, xlabel=True)
  n = {c: len(sel[c]) for c in CONDS}
  handles = [Line2D([], [], color=COLORS[c], lw=1.2, marker=MARKERS[c], ms=3.5, markeredgecolor='white',
                    markeredgewidth=0.5, label=f'{c} (n={n[c]})') for c in CONDS]
  handles += [Patch(color=INK2, alpha=0.15, lw=0, label='range over seeds')]
  fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
             handlelength=1.8, columnspacing=1.0)
  fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(out_dir, f'fig5_zipf.{ext}'), dpi=300)
  plt.close(fig)
  with open(os.path.join(out_dir, 'fig5_curves.csv'), 'w') as f:
    f.write('\n'.join(csv) + '\n')


def fig_e4lr(e4, out_dir, lrs=(1e-4, 3e-5), conds=('AA', 'AM')):
  """E4lr check: AA and AM with Zipf classes at lr 1e-4 (E4) and 3e-5 (E4lr).

  One thin line per seed (no mean), so runs that stop early still show all their data and every
  seed's collapse is visible. Colour = condition; solid = 3e-5, dashed and lighter = 1e-4 (the E4
  reference). Panels: training loss (rolling median over 5 evaluations, so the dashes stay
  visible), W_U stable rank, ||W_U||_F. The CSV holds the plotted (smoothed) values.
  """
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.ticker import FuncFormatter
  from matplotlib.lines import Line2D
  style(plt)
  ls_of = {lrs[0]: (0, (4, 1.6)), lrs[1]: '-'}
  groups = {(c, lr): [r for r in e4 if r['cond'] == c and np.isclose(r['lr'], lr)] for c in conds for lr in lrs}
  fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.05))
  csv = ['cond,lr,seed,metric,sequences_M,value']
  panels = [('loss', 'training loss', True), ('w:unembed/srank', WU_SRANK, True),
            ('w:unembed/fro', WU_NORM, False)]
  for ax, (key, title, logy) in zip(axes, panels):
    for (c, lr), group in groups.items():
      for r in group:
        y = np.asarray(series(r, key), float)
        if key == 'loss':
          y = np.array([np.nanmedian(y[max(0, i - 2):i + 3]) for i in range(len(y))])
        ok = np.isfinite(y)
        t = np.asarray(r['t'], float)[ok]
        tg = T_GRID[T_GRID <= t[-1]]
        v = np.interp(tg, t, y[ok])
        ref = lr == lrs[0]
        ax.plot(tg / 1e6, v, color=COLORS[c], lw=0.9, ls=ls_of[lr], alpha=0.55 if ref else 1.0,
                zorder=2 if ref else 3)
        csv += [f'{c},{lr:g},{r["seed"]},{key},{x:.6g},{val:.5g}' for x, val in zip(tg / 1e6, v)]
    if logy:
      ax.set_yscale('log')
      ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0, which='major')
    ax.set_title(title, loc='left')
    seq_axis(ax)
  n = {k: len(g) for k, g in groups.items()}
  handles = [Line2D([], [], color=COLORS[c], lw=1.4, label=c) for c in conds]
  handles += [Line2D([], [], color=INK2, lw=1.0, ls=ls_of[lr], alpha=0.55 if lr == lrs[0] else 1.0,
                     label=f'lr {lr:.0e}'.replace('e-0', 'e-') + f' (n={n[(conds[0], lr)]} per condition)')
              for lr in (lrs[1], lrs[0])]
  fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
             handlelength=2.4, columnspacing=1.2)
  fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(out_dir, f'fig6_e4lr.{ext}'), dpi=300)
  plt.close(fig)
  with open(os.path.join(out_dir, 'fig6_curves.csv'), 'w') as f:
    f.write('\n'.join(csv) + '\n')


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--runs_dir', default=os.path.expanduser('~/nndl-icl-work/runs_l4'))
  p.add_argument('--out_dir', required=True)
  p.add_argument('--no_stats', action='store_true')
  a = p.parse_args()
  os.makedirs(a.out_dir, exist_ok=True)
  runs = load(a.runs_dir)
  print(f'{len(runs)} finished E1 runs')
  t_max, l_min = fig_strategy(runs, a.out_dir)
  print(f'figure 1: sequences up to {t_max / 1e6:.1f}M, loss down to {l_min:.4f}')
  fig_phase(runs, a.out_dir)
  fig_mechanism(runs, load(a.runs_dir, 'E3_'), a.out_dir)
  e4 = load(a.runs_dir, 'E4_')
  fig_zipf(e4, a.out_dir)
  fig_e4lr(e4, a.out_dir)
  if not a.no_stats:
    text = stats_report(runs)
    with open(os.path.join(a.out_dir, 'stats_2x2.txt'), 'w') as f:
      f.write(text + '\n')
    print(text)
  print('wrote', a.out_dir)


if __name__ == '__main__':
  main()
