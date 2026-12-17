"""Figure 6: per-class in-weights accuracy against class frequency (Zipf), from eval_per_class.py.

Light: reads the .npz files only (a few MB), so it runs on the Mac.

Inputs: --in_dir with one <run>.npz per run, named E4_<cond>_..._zipf1_s<seed> (Zipf) or
E1_<cond>_..._s<seed> (uniform, used as the reference line).

Outputs in --out_dir:
  per_class.png / .pdf   accuracy vs frequency rank, (a) final checkpoint, (b) 16M sequences
  per_class_bins.csv     the plotted values (table view of the figure)
  per_class_summary.txt  per-run head/tail accuracy and exact permutation tests on the tail

Measure: the "copy" form (the query's label is in the context, paired with a wrong exemplar;
`iwl_copy_avail`), full-vocabulary argmax. That is what the late-training CIWL strategy
needs. The "pure" form (label absent) is near 0 for every trained model and is reported in the
summary only.
"""
import argparse
import glob
import itertools
import os
import re

import numpy as np

# Validated categorical order (dataviz reference palette, adjacent pairs, light mode); the same
# colors as analyze.py. Aqua and yellow are below 3:1 contrast, so lines are direct-labeled.
COLORS = {'AA': '#2a78d6', 'AM': '#eb6834', 'MA': '#1baf7a', 'MM': '#eda100'}
MARKERS = {'AA': 'o', 'AM': 's', 'MA': '^', 'MM': 'D'}
UNIFORM = '#8a8984'
CONDS = ['AA', 'AM', 'MA', 'MM']
TAIL = slice(6400, None)  # ranks 6401-12800: the rarer half of the classes
HEAD = slice(0, 100)


def load(in_dir):
  runs = []
  for path in sorted(glob.glob(os.path.join(in_dir, '*.npz'))):
    name = os.path.basename(path)[:-4]
    m = re.match(r'(E\d)_(AA|AM|MA|MM)_.*_s(\d+)$', name)
    if not m:
      continue
    d = np.load(path)
    runs.append(dict(name=name, zipf='zipf' in name, cond=m.group(2), seed=int(m.group(3)),
                     iters=d['iters'], count=d['count'].astype(float),
                     copy=d['copy_acc'] / d['count'], ctx=d['copy_ctx_acc'] / d['count'],
                     pure=d['pure_acc'] / d['count']))
  return runs


def at(run, key, it):
  """Per-class accuracy at checkpoint `it` ('final' = last), or None if that checkpoint is missing."""
  if it == 'final':
    return run[key][-1]
  idx = np.flatnonzero(run['iters'] == it)
  return run[key][idx[0]] if len(idx) else None


def spread(ys, min_gap):
  """Move sorted label positions apart until neighbours are at least min_gap apart."""
  order = np.argsort(ys)
  y = np.asarray(ys, float)[order]
  for _ in range(100):
    gaps = np.diff(y)
    k = np.flatnonzero(gaps < min_gap - 1e-9)
    if not len(k):
      break
    k = k[0]
    mid = (y[k] + y[k + 1]) / 2
    y[k], y[k + 1] = mid - min_gap / 2, mid + min_gap / 2
  out = np.empty_like(y)
  out[order] = y
  return out


def perm_test(a, b):
  """Exact two-sided permutation test for a difference in means."""
  a, b = np.asarray(a, float), np.asarray(b, float)
  pooled = np.concatenate([a, b])
  obs = abs(a.mean() - b.mean())
  hits = total = 0
  for idx in itertools.combinations(range(len(pooled)), len(a)):
    mask = np.zeros(len(pooled), bool)
    mask[list(idx)] = True
    hits += abs(pooled[mask].mean() - pooled[~mask].mean()) >= obs - 1e-12
    total += 1
  return hits / total


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--in_dir', required=True)
  p.add_argument('--out_dir', required=True)
  p.add_argument('--bins', type=int, default=14)
  p.add_argument('--lr_tag', default='1e-4',
                 help='Only runs with _lr<tag>_ in their name (E4_ also holds the E4lr check at 3e-5).')
  a = p.parse_args()
  os.makedirs(a.out_dir, exist_ok=True)
  runs = [r for r in load(a.in_dir) if f'_lr{a.lr_tag}_' in r['name']]
  zipf = [r for r in runs if r['zipf']]
  unif = [r for r in runs if not r['zipf']]
  n_classes = len(zipf[0]['count'])
  ranks = np.arange(1, n_classes + 1)
  edges = np.unique(np.round(np.logspace(0, np.log10(n_classes + 1), a.bins + 1)).astype(int))
  centers = np.sqrt(edges[:-1] * edges[1:])

  def binned(acc):
    return np.array([acc[(ranks >= lo) & (ranks < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])

  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  # Same style as report_figs.py: 5.5 in wide (the NeurIPS text width), 7 pt text.
  plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
                       'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                       'axes.spines.top': False, 'axes.spines.right': False,
                       'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b',
                       'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.linewidth': 0.6,
                       'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42,
                       'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
  fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True)
  rows = {}
  panels = [('final', '(a) end of training (early stop or 64M cap)'), (16_000_000, '(b) after 16M sequences')]
  n_seeds = {c: sum(r['cond'] == c for r in zipf) for c in CONDS}
  for ax, (it, title) in zip(axes, panels):
    ends = []
    ref = [binned(at(r, 'copy', it)) for r in unif if at(r, 'copy', it) is not None]
    if ref:
      ref = np.mean(ref, axis=0)
      ax.plot(centers, ref, color=UNIFORM, lw=1.1, ls='--', zorder=1,
              label=f'uniform classes, all 4 (n={len(unif)})')
      rows[(str(it), 'uniform')] = (ref, ref, ref, len(unif))
    for c in CONDS:
      curves = [binned(at(r, 'copy', it)) for r in zipf if r['cond'] == c and at(r, 'copy', it) is not None]
      if not curves:
        continue
      curves = np.array(curves)
      mean, lo, hi = curves.mean(0), curves.min(0), curves.max(0)
      rows[(str(it), c)] = (mean, lo, hi, len(curves))
      ax.fill_between(centers, lo, hi, color=COLORS[c], alpha=0.15, lw=0, zorder=2)
      ax.plot(centers, mean, color=COLORS[c], lw=1.3, marker=MARKERS[c], ms=3.2,
              markeredgecolor='white', markeredgewidth=0.5, zorder=3, label=f'{c} (n={len(curves)})')
      # A run that stopped before this checkpoint is missing here; say so in the label.
      ends.append((mean[-1], c if len(curves) == n_seeds[c] else f'{c} (n={len(curves)})'))
    for y, (_, text) in zip(spread([e[0] for e in ends], 0.07), ends):
      ax.annotate(text, (centers[-1], y), xytext=(4, 0), textcoords='offset points',
                  color='#0b0b0b', fontsize=6.5, va='center')
    ax.set_xscale('log')
    ax.set_xlim(0.8, n_classes * 1.6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f'{v / 1000:g}k' if v >= 1000 else f'{v:g}'))
    ax.set_ylim(0, 1.05)
    ax.axhline(0, color='#d6d5d0', lw=0.8, zorder=0)
    ax.grid(axis='y', color='#ebeae6', lw=0.6)
    ax.set_title(title, loc='left', color='#0b0b0b')
    ax.set_xlabel('class frequency rank (1 = most frequent)')
  axes[0].set_ylabel('accuracy, correct label in context\n(CIWL, full vocabulary)')
  axes[0].legend(frameon=False, fontsize=6.5, loc='lower left', handlelength=1.8)
  fig.tight_layout(w_pad=2.5)
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(a.out_dir, f'per_class.{ext}'), dpi=300)

  with open(os.path.join(a.out_dir, 'per_class_bins.csv'), 'w') as f:
    f.write('checkpoint,group,n_runs,rank_lo,rank_hi,mean,min,max\n')
    for (it, g), (mean, lo, hi, n) in rows.items():
      for k in range(len(centers)):
        f.write(f'{it},{g},{n},{edges[k]},{edges[k + 1] - 1},{mean[k]:.4f},{lo[k]:.4f},{hi[k]:.4f}\n')

  lines = ['Per-class accuracy (eval_per_class.py). copy = correct label in context (CIWL), '
           'full vocabulary; ctx = same, argmax over context labels only (chance 0.5); '
           'pure = label not in context.',
           'head = ranks 1-100, tail = ranks 6401-12800 (rarer half). Values at the final checkpoint.', '',
           f'{"run":34s} {"final_M":>7s} {"copy":>6s} {"head":>6s} {"tail":>6s} {"ctx_tail":>8s} {"pure":>6s}']
  for r in sorted(runs, key=lambda r: (not r['zipf'], r['cond'], r['seed'])):
    cp, cx, pu = at(r, 'copy', 'final'), at(r, 'ctx', 'final'), at(r, 'pure', 'final')
    lines.append(f'{r["name"]:34s} {r["iters"][-1] / 1e6:7.1f} {cp.mean():6.3f} {cp[HEAD].mean():6.3f} '
                 f'{cp[TAIL].mean():6.3f} {cx[TAIL].mean():8.3f} {pu.mean():6.3f}')
  # Final checkpoints come at different lengths (early stop); 16M is the same length for every
  # run that got there.
  for it, what in [('final', 'the final checkpoint, different lengths'), (16_000_000, '16M sequences')]:
    tail = {}
    for r in sorted(zipf, key=lambda r: (r['cond'], r['seed'])):
      cp = at(r, 'copy', it)
      if cp is not None:
        tail.setdefault(r['cond'], []).append(cp[TAIL].mean())
    lines += ['', f'Zipf, tail accuracy at {what}, mean over seeds:']
    lines += [f'  {c}: {np.mean(v):.3f}  (n={len(v)}: {", ".join(f"{x:.3f}" for x in v)})' for c, v in tail.items()]
    lines += [f'Exact two-sided permutation tests on tail accuracy ({what}):']
    tests = [('MM vs AA', tail.get('MM'), tail.get('AA')), ('AM vs AA', tail.get('AM'), tail.get('AA')),
             ('MA vs AA', tail.get('MA'), tail.get('AA')), ('AM vs MA', tail.get('AM'), tail.get('MA'))]
    if all(c in tail for c in CONDS):
      tests += [('readout Muon (AM+MM) vs Adam (AA+MA)', tail['AM'] + tail['MM'], tail['AA'] + tail['MA']),
                ('attention Muon (MA+MM) vs Adam (AA+AM)', tail['MA'] + tail['MM'], tail['AA'] + tail['AM'])]
    for label, x, y in tests:
      if x and y:
        lines.append(f'  {label:40s} diff {np.mean(x) - np.mean(y):+.3f}  p = {perm_test(x, y):.3f}  '
                     f'(n = {len(x)} vs {len(y)})')
  text = '\n'.join(lines)
  with open(os.path.join(a.out_dir, 'per_class_summary.txt'), 'w') as f:
    f.write(text + '\n')
  print(text)


if __name__ == '__main__':
  main()
