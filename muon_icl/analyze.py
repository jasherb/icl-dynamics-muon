"""Summarize Muon x ICL runs: transience metrics per run, tables, and figures.

Metrics (defined in the report, Sec. 3), from a(t) = the `icl` evaluator's
in_context_acc (argmax restricted to the two labels in context), after a rolling median over 3
evals to suppress eval noise. Its chance level is c = 0.5 throughout: before ICL emerges and
after it fades, the model copies a context label at random. (The full-vocabulary `acc` first
rises 0 -> 0.5 as the model learns to copy *some* context label; this is not ICL. Its peak
is reported as a secondary column.)
  A*      peak accuracy;      t*  time of the peak (sequences seen)
  t_on    first t with a(t) >= c + 0.5 (A* - c)
  tau     first t > t* with a(t) <= c + 0.5 (A* - c), minus t*   (NaN + censored=1 if never)
  icl_area  integral of max(a - c, 0) dt  (in units of 1e6 sequences)
Also: final IWL / CIWL / flip accuracies, final training loss, ICL accuracy at fixed training
loss levels (to separate "faster" from "different"), and mechanism summaries if logged.

Usage:
  python muon_icl/analyze.py --runs_dir RUNS [--prefix E1_] [--out_dir RUNS/_analysis]
"""
import argparse
import glob
import json
import os

import h5py
import numpy as np

CHANCE = 0.5  # chance level of in_context_acc (two labels in context)
LOSS_LEVELS = [6.0, 4.0, 2.0, 1.0, 0.5]


def condition_of(cfg):
  opt = cfg.get('optimizer')
  if opt == 'adam':
    return 'AA'
  if opt == 'muon_routed':
    return ('M' if cfg.get('muon_attn') else 'A') + ('M' if cfg.get('muon_readout') else 'A')
  return opt.upper()


def seed_of(cfg):
  s = cfg.get('init_seed')
  if isinstance(s, list):  # PRNGKey serialized
    s = s[-1]
  return int((int(s) - 5) // 100)


def acc_curve(f, evaluator, metric='acc'):
  key = f'{evaluator}/{metric}'
  if key not in f:
    return None
  x = f[key][:]
  return x.astype(float) if x.ndim == 1 else x.astype(float).mean(axis=1)


def rolling_median(x, w=3):
  if len(x) < w:
    return x.copy()
  pad = w // 2
  xp = np.pad(x, pad, mode='edge')
  return np.array([np.median(xp[i:i + w]) for i in range(len(x))])


def transience(t, a):
  a_s = rolling_median(a)
  k = int(np.argmax(a_s))
  peak, t_peak = a_s[k], t[k]
  thr = CHANCE + 0.5 * (peak - CHANCE)
  on = np.where(a_s >= thr)[0]
  t_on = t[on[0]] if len(on) else np.nan
  after = np.where(a_s[k:] <= thr)[0]
  if len(after):
    tau, censored = t[k + after[0]] - t_peak, 0
  else:
    tau, censored = np.nan, 1
  area = np.trapz(np.clip(a - CHANCE, 0, None), t) / 1e6
  return dict(A_star=peak, t_star=t_peak, t_on=t_on, tau=tau, censored=censored, icl_area=area)


def train_loss_per_eval(f, t):
  if 'train_loss' not in f or f['train_loss'].shape[0] == 0:
    return None
  L, it = f['train_loss'][:], f['train_iter'][:]
  # interpolate loss at eval times (log_means_only stores one value per interval)
  return np.interp(t, it, L, left=np.nan)


def load_run(run_dir, include_unfinished=False):
  cfg = json.load(open(os.path.join(run_dir, 'config.json')))
  with h5py.File(os.path.join(run_dir, 'log.h5'), 'r') as f:
    if 'final_iter' not in f.attrs and not include_unfinished:
      return None  # unfinished
    t = f['eval_iter'][:].astype(float)
    # an interrupted run may have written eval metrics for one more eval than eval_iter (or
    # vice versa); truncate everything to the common length below
    n = min([len(t)] + [f[f'{k}/acc'].shape[0] for k in ['icl', 'pure_iwl', 'iwl_copy_avail', 'flip_icl'] if f'{k}/acc' in f])
    t = t[:n]
    curves = {k: acc_curve(f, k) for k in ['icl', 'pure_iwl', 'iwl_copy_avail', 'flip_icl', 'train_eval']}
    curves['icl_ic'] = acc_curve(f, 'icl', 'in_context_acc')      # primary ICL metric
    curves['flip_ic'] = acc_curve(f, 'flip_icl', 'in_context_acc')  # 1 = ICL, 0 = CIWL
    curves['icl_ctx_prob'] = acc_curve(f, 'icl', 'use_context_prob')
    curves = {k: (None if v is None else v[:n]) for k, v in curves.items()}
    loss = train_loss_per_eval(f, t)
    mech = {}
    for k in ['mech/flip_icl/l2_ind', 'mech/flip_icl/l1_prev', 'mech/flip_icl/l2_to_icl']:
      if k in f:
        mech[k] = f[k][:n]
    weights = {}
    if 'weights' in f:
      for name in f['weights']:
        for s in f['weights'][name]:
          weights[f'{name}/{s}'] = f['weights'][name][s][:n]
    stopped = bool(f.attrs.get('stopped_early', False))
    finished = 'final_iter' in f.attrs
  return dict(name=os.path.basename(run_dir), cfg=cfg, cond=condition_of(cfg), lr=cfg['lr'],
              seed=seed_of(cfg), wd=cfg.get('weight_decay', 0.0), zipf=cfg.get('zipf_alpha', 0.0),
              t=t, curves=curves, loss=loss, mech=mech, weights=weights, stopped=stopped,
              finished=finished)


def summarize(run):
  row = dict(name=run['name'], cond=run['cond'], lr=run['lr'], seed=run['seed'], wd=run['wd'],
             zipf=run['zipf'], final_iter=run['t'][-1], stopped_early=int(run['stopped']),
             finished=int(run['finished']))
  row.update(transience(run['t'], run['curves']['icl_ic']))
  row['icl_fullacc_peak'] = float(np.max(run['curves']['icl']))
  # Strategy switch on flip data (ICL and CIWL in direct competition): first time after the
  # flip peak at which CIWL is preferred (flip in-context acc <= 0.5). More sensitive than tau.
  fl = run['curves']['flip_ic']
  if fl is not None:
    fs = rolling_median(fl)
    k = int(np.argmax(fs))
    below = np.where(fs[k:] <= 0.5)[0]
    row['flip_peak'] = fs[k]
    row['t_flip'] = run['t'][k + below[0]] if (len(below) and fs[k] > 0.6) else np.nan
    row['flip_min_after_peak'] = float(fs[k:].min())
    row['t_flip_peak'] = run['t'][k]
  for k, short in [('pure_iwl', 'iwl'), ('iwl_copy_avail', 'ciwl'), ('flip_ic', 'flip_ic'), ('icl_ic', 'icl_ic'), ('icl', 'icl_fullacc')]:
    c = run['curves'][k]
    row[f'{short}_final'] = c[-1] if c is not None else np.nan
  if run['loss'] is not None:
    L = run['loss']
    row['loss_final'] = L[-1]
    a = run['curves']['icl_ic']
    # loss-matched timing: training loss when ICL appears and when CIWL takes over
    for name in ['t_on', 't_flip']:
      x = row.get(name, np.nan)
      row[f'loss_at_{name}'] = float(np.interp(x, run['t'], L)) if np.isfinite(x) else np.nan
    for lv in LOSS_LEVELS:
      hit = np.where(L <= lv)[0]
      row[f'icl_at_loss{lv:g}'] = a[hit[0]] if len(hit) else np.nan
  if 'mech/flip_icl/l2_ind' in run['mech']:
    ind = run['mech']['mech/flip_icl/l2_ind'].max(axis=1)  # strongest head
    row['ind_max'] = ind.max()
    row['ind_final'] = ind[-1]
  for k in ['unembed/fro', 'L0_o/fro', 'L1_o/fro', 'unembed/srank']:
    if k in run['weights']:
      row[f'w_{k.replace("/", "_")}_final'] = run['weights'][k][-1]
  return row


def write_csv(rows, path):
  keys = []
  for r in rows:
    for k in r:
      if k not in keys:
        keys.append(k)
  with open(path, 'w') as f:
    f.write(','.join(keys) + '\n')
    for r in rows:
      f.write(','.join('' if r.get(k) is None else str(r.get(k)) for k in keys) + '\n')


def group_table(rows):
  groups = {}
  for r in rows:
    groups.setdefault((r['cond'], r['lr'], r['wd'], r['zipf']), []).append(r)
  lines = ['cond  lr       wd      zipf  n  A*(in-ctx)  t*(M)        tau(M) [censored]   iwl_final  loss_final'
           '  |  t_on(M)  t_flip(M)  loss@t_flip']
  for key in sorted(groups):
    g = groups[key]
    f = lambda k: np.array([x.get(k, np.nan) for x in g], dtype=float)
    ms = lambda v: f'{np.nanmean(v):.3f}±{np.nanstd(v):.3f}' if np.any(np.isfinite(v)) else 'nan'
    lines.append(f'{key[0]:4s}  {key[1]:.0e}  {key[2]:.0e}  {key[3]:.1f}  {len(g)}  {ms(f("A_star"))}  '
                 f'{ms(f("t_star") / 1e6)}  {ms(f("tau") / 1e6)} [{int(np.nansum(f("censored")))}]  '
                 f'{ms(f("iwl_final"))}  {ms(f("loss_final"))}  |  {ms(f("t_on") / 1e6)}  '
                 f'{ms(f("t_flip") / 1e6)}  {ms(f("loss_at_t_flip"))}')
  return '\n'.join(lines)


# Validated colorblind-safe order (dataviz reference palette); the matplotlib defaults failed
# the CVD check (orange vs green). Shared with plot_per_class.py.
COLORS = {'AA': '#2a78d6', 'AM': '#eb6834', 'MA': '#1baf7a', 'MM': '#eda100', 'SGD': '#8a8984'}
# Variants figure (colour = training variant, panel = condition): plain runs in neutral gray,
# the rest from categorical slots 5-7 (magenta, violet, green), so the four condition hues above
# keep their meaning across figures. Validated (all pairs, light); magenta is under 3:1 contrast,
# so the figure keeps its legend.
VARIANT_PLAIN = '#8a8984'
VARIANT_COLORS = ['#e87ba4', '#6250d6', '#008300']


def plot_all(runs, out_dir):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  lrs = sorted({r['lr'] for r in runs})
  conds = [c for c in COLORS if any(r['cond'] == c for r in runs)]
  # every condition in the legend, even if the first panel lacks some
  cond_handles = [matplotlib.lines.Line2D([], [], color=COLORS[c], label=c) for c in conds]

  # 1. strategy curves per lr (rows) and condition (cols)
  fig, axes = plt.subplots(len(lrs), len(conds), figsize=(3.2 * len(conds), 2.4 * len(lrs)), squeeze=False, sharey=True)
  for i, lr in enumerate(lrs):
    for j, c in enumerate(conds):
      ax = axes[i, j]
      for r in runs:
        if r['lr'] != lr or r['cond'] != c or r['wd'] != 0 or r['zipf'] != 0:
          continue
        for k, col, lab in [('icl_ic', 'C3', 'ICL (in-context acc)'), ('pure_iwl', 'C0', 'IWL'),
                            ('iwl_copy_avail', 'C2', 'CIWL'), ('flip_ic', 'C4', 'flip (1=ICL, 0=CIWL)')]:
          if r['curves'][k] is not None:
            ax.plot(r['t'] / 1e6, r['curves'][k], color=col, alpha=0.7, lw=1, label=lab if r['seed'] == 0 else None)
      ax.set_title(f'{c}, lr={lr:.0e}', fontsize=9)
      ax.set_xscale('log')  # events at high lr happen in the first few M of a 64M run
      ax.set_xlim(0.1, 70)  # same range in every panel (runs are capped at 64M)
      ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
      ax.set_ylim(0, 1.02)
      if i == len(lrs) - 1:
        ax.set_xlabel('sequences (M)')
      if j == 0:
        ax.set_ylabel('accuracy')
  axes[0, 0].legend(fontsize=7)
  fig.tight_layout()
  fig.savefig(os.path.join(out_dir, 'strategy_curves.png'), dpi=130)
  plt.close(fig)

  # 2. ICL vs training loss
  fig, axes = plt.subplots(2, len(lrs), figsize=(3.4 * len(lrs), 5.2), squeeze=False, sharey=True)
  for row, (key, ylab) in enumerate([('icl_ic', 'held-out ICL (in-context acc)'),
                                     ('flip_ic', 'flip in-context acc (1=ICL, 0=CIWL)')]):
    for i, lr in enumerate(lrs):
      ax = axes[row, i]
      for r in runs:
        if r['lr'] != lr or r['loss'] is None or r['wd'] != 0 or r['zipf'] != 0 or r['curves'][key] is None:
          continue
        ax.plot(r['loss'], r['curves'][key], color=COLORS.get(r['cond'], 'k'), alpha=0.7, lw=1,
                label=r['cond'] if r['seed'] == 0 else None)
      if ax.lines:  # empty when every run at this lr is a variant (e.g. --prefix E4_ alone)
        ax.invert_xaxis()
        ax.set_xscale('log')
      ax.set_title(f'lr={lr:.0e}', fontsize=9)
      if row == 1:
        ax.set_xlabel('training loss (log, decreasing →)')
    axes[row, 0].set_ylabel(ylab, fontsize=8)
  axes[0, 0].legend(handles=cond_handles, fontsize=7)
  fig.tight_layout()
  fig.savefig(os.path.join(out_dir, 'icl_vs_loss.png'), dpi=130)
  plt.close(fig)

  # 3. mechanism + norms over time (seed 0, each lr)
  have_mech = [r for r in runs if 'mech/flip_icl/l2_ind' in r['mech']]
  if have_mech:
    fig, axes = plt.subplots(len(lrs), 3, figsize=(10, 2.4 * len(lrs)), squeeze=False)
    for i, lr in enumerate(lrs):
      for r in have_mech:
        if r['lr'] != lr or r['seed'] != 0 or r['wd'] != 0 or r['zipf'] != 0:
          continue
        col = COLORS.get(r['cond'], 'k')
        axes[i, 0].plot(r['t'] / 1e6, r['mech']['mech/flip_icl/l2_ind'].max(1), color=col, label=r['cond'])
        axes[i, 1].plot(r['t'] / 1e6, r['mech']['mech/flip_icl/l1_prev'].max(1), color=col)
        if 'unembed/fro' in r['weights']:
          axes[i, 2].plot(r['t'] / 1e6, r['weights']['unembed/fro'], color=col)
      axes[i, 0].set_ylabel(f'lr={lr:.0e}')
    axes[0, 0].set_title('L2 induction strength (max head)', fontsize=9)
    axes[0, 1].set_title('L1 prev-token score (max head)', fontsize=9)
    axes[0, 2].set_title('||W_U||_F', fontsize=9)
    axes[0, 0].legend(handles=cond_handles, fontsize=7)
    for ax in axes[-1]:
      ax.set_xlabel('sequences (M)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'mechanism.png'), dpi=130)
    plt.close(fig)

  # 4. E3/E4 variants (L2 penalty, Zipf data) against the plain runs at the same lr and condition
  variants = [r for r in runs if r['wd'] != 0 or r['zipf'] != 0]
  if variants:
    vconds = [c for c in COLORS if any(r['cond'] == c for r in variants)]
    vlrs = {(r['cond'], r['lr']) for r in variants}
    def vkey(r):  # sort key: plain first, then penalties by strength, then Zipf
      return (0, 0) if not (r['zipf'] or r['wd']) else ((2, r['zipf']) if r['zipf'] else (1, r['wd']))
    def vlabel(r):
      return 'Zipf a={:g}'.format(r['zipf']) if r['zipf'] else ('L2 {:.0e}'.format(r['wd']) if r['wd'] else 'plain')
    keyed = {vlabel(r): vkey(r) for r in runs if (r['cond'], r['lr']) in vlrs}
    labels = sorted(keyed, key=keyed.get)
    rest = [lab for lab in labels if lab != 'plain']
    if len(rest) > len(VARIANT_COLORS):
      raise ValueError(f'{len(rest)} variants but {len(VARIANT_COLORS)} validated colours; facet instead')
    vcol = {'plain': VARIANT_PLAIN, **dict(zip(rest, VARIANT_COLORS))}
    panels = [('flip_ic', 'flip in-context acc (1=ICL, 0=CIWL)'), ('icl_ic', 'held-out ICL'),
              ('unembed/fro', '||W_U||_F')]
    fig, axes = plt.subplots(len(panels), len(vconds), figsize=(4 * len(vconds), 2.6 * len(panels)), squeeze=False)
    for j, c in enumerate(vconds):
      lr = next(l for cc, l in vlrs if cc == c)
      for r in runs:
        if r['cond'] != c or r['lr'] != lr:
          continue
        lab = vlabel(r)
        for i, (k, _) in enumerate(panels):
          y = r['weights'].get(k) if '/' in k else r['curves'][k]
          if y is not None:
            axes[i, j].plot(r['t'] / 1e6, y, color=vcol[lab], alpha=0.6, lw=1)
      axes[0, j].set_title(f'{c}, lr={lr:.0e}', fontsize=9)
      for i, (k, ylab) in enumerate(panels):
        axes[i, j].set_xscale('log')
        axes[i, j].set_xlim(0.1, 70)
        axes[i, j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if j == 0:
          axes[i, j].set_ylabel(ylab, fontsize=8)
      axes[-1, j].set_xlabel('sequences (M)')
    axes[0, 0].legend(handles=[matplotlib.lines.Line2D([], [], color=vcol[l], label=l) for l in labels], fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'variants.png'), dpi=130)
    plt.close(fig)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--runs_dir', default=os.path.expanduser('~/nndl-icl-work/runs'))
  p.add_argument('--prefix', nargs='+', default=[''],
                 help='Only runs whose name starts with one of these (e.g. E1_ E3_ E4_).')
  p.add_argument('--out_dir', default=None)
  p.add_argument('--no_plots', action='store_true')
  p.add_argument('--include_unfinished', action='store_true', help='Also analyze interrupted runs (up to their last eval).')
  a = p.parse_args()
  out_dir = a.out_dir or os.path.join(a.runs_dir, '_analysis')
  os.makedirs(out_dir, exist_ok=True)

  runs = []
  dirs = sorted({d for pre in a.prefix for d in glob.glob(os.path.join(a.runs_dir, pre + '*'))})
  for d in dirs:
    if os.path.basename(d).startswith('_') or os.path.basename(d) == 'default_eval':
      continue
    if not os.path.exists(os.path.join(d, 'log.h5')):
      continue
    try:
      r = load_run(d, include_unfinished=a.include_unfinished)
    except Exception as e:  # e.g. a log interrupted mid-write
      print('skipping', d, ':', e)
      continue
    if r is not None:
      runs.append(r)
  print(f'{len(runs)} runs ({sum(r["finished"] for r in runs)} finished)')
  if not runs:
    return
  rows = [summarize(r) for r in runs]
  write_csv(rows, os.path.join(out_dir, 'runs.csv'))
  table = group_table(rows)
  print(table)
  with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
    f.write(table + '\n')
  if not a.no_plots:
    plot_all(runs, out_dir)
  print('wrote', out_dir)


if __name__ == '__main__':
  main()
