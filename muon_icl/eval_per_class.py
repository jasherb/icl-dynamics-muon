"""Per-class in-weights accuracy of saved checkpoints, for the Zipf frequency analysis.

The logged `pure_iwl` and `iwl_copy_avail` evaluators cover only the first 1600 classes, which
under Zipf are the 1600 most frequent. This script tests every training class.

Every sequence has:
  - a context of `train_context_len` items from distinct classes, none equal to the query
    class;
  - exemplars from the training exemplars;
  - labels that are class indices, with no relabeling.
Each sequence is evaluated in two forms:
  pure  the query's label is not in the context (`pure_iwl`): needs pure IWL.
  copy  the query's label replaces the label at one random context position, so it is paired
        with an exemplar of another class (`iwl_copy_avail`, assign_query_label_random). This
        is what a CIWL model (the late-training strategy) needs.

Every class is the query exactly `--per_class` times. One fixed set of sequences (seed
`--seed`) is used for every checkpoint of every run, so all numbers are directly comparable.
Class index c has Zipf rank c + 1 (see main.py: zipf_ranks = arange(1, n + 1)).

Output: one <run>.npz per run in --out_dir, with
  iters          [K]     checkpoint iterations (sequences seen)
  pure_acc       [K, C]  correct full-vocabulary argmax predictions per class, pure form
  pure_prob      [K, C]  summed probability of the correct label, pure form
  copy_acc       [K, C]  same, copy form, full vocabulary
  copy_ctx_acc   [K, C]  copy form, argmax restricted to the context labels (chance 1/ctx)
  copy_prob      [K, C]  summed probability of the correct label, copy form
  count          [C]     test sequences per class (= --per_class)
  wu_sv          [K, D]  singular values of the readout W_U [C, D]
  wu_u           [K, C, 3]  its top-3 left singular vectors, over classes (sign arbitrary)
  wu_bias        [K, C]  the readout bias
  norm_w, norm_b [K, D]  gain and bias of the final norm before W_U (the effective readout is
                         W_U diag(norm_w))
  wue_sv         [K, D]  singular values of the effective readout W_U diag(norm_w)
  wu_rownorm     [K, C]  norm of each class's row of W_U
  wu_rownorm_res2 [K, C] the same after removing the top-2 singular directions (the part
                         that is specific to the class)
The W_U entries test what its single dominant direction under Adam + Zipf encodes
(e.g. correlation of wu_u[:, :, 0] with log class frequency).

Usage, from the repo root:
  python muon_icl/eval_per_class.py --ckpt_root DIR --out_dir OUT --runs RUN [RUN ...]
DIR/<run>/config.json and DIR/<run>/checkpoints/*.eqx must exist (a run folder works).
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import equinox as eqx  # noqa: E402

import main  # noqa: E402
import main_utils  # noqa: E402
import opto  # noqa: E402


def load_opts(cfg_path, data_file=None):
  argv = sys.argv
  sys.argv = [argv[0]]  # get_opts_from_json_file parses sys.argv; keep our flags out of it
  try:
    opts = main_utils.get_opts_from_json_file(cfg_path)
  finally:
    sys.argv = argv
  if data_file:
    opts.data_file = data_file
  return opts


def make_sequences(n_classes, n_exemplars, context_len, per_class, seed):
  """Class and exemplar indices, [N, context_len + 1]; the query is the last position."""
  k_ctx, k_ex = jax.random.split(jax.random.PRNGKey(seed))
  q = jnp.repeat(jnp.arange(n_classes), per_class)
  n = q.shape[0]
  # Distinct context classes, all != query: draw from the classes not yet used, by shifting a
  # uniform index past each excluded value in increasing order.
  ctx = []
  for j, k in enumerate(jax.random.split(k_ctx, context_len)):
    r = jax.random.randint(k, (n,), 0, n_classes - 1 - j)
    excluded = jnp.sort(jnp.stack([q] + ctx, axis=1), axis=1)
    for t in range(excluded.shape[1]):
      r = r + (r >= excluded[:, t])
    ctx.append(r)
  cls = jnp.stack(ctx + [q], axis=1)
  k_ex, k_pos = jax.random.split(k_ex)
  ex = jax.random.randint(k_ex, cls.shape, 0, n_exemplars)
  copy_pos = jax.random.randint(k_pos, (n,), 0, context_len)  # where the copy form puts the label
  return np.asarray(cls), np.asarray(ex), np.asarray(copy_pos)


def ckpt_template(opts, data_dim):
  model = main_utils.get_model_from_opts(opts, input_shape=(data_dim,))
  optimizer = main_utils.get_optimizer_from_opts(opts, model=model)
  opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
  key = jax.random.PRNGKey(0)
  return {'iter': -1,
          'seeds': {'eval_model_seed': key, 'train_data_seed': key, 'train_model_seed': key},
          'opt_state': opt_state,
          'model': model}


def main_cli():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--ckpt_root', required=True)
  p.add_argument('--out_dir', required=True)
  p.add_argument('--runs', nargs='+', required=True)
  p.add_argument('--per_class', type=int, default=32)
  p.add_argument('--batch', type=int, default=1024)
  p.add_argument('--seed', type=int, default=12345)
  p.add_argument('--ckpts', choices=['all', 'final'], default='all')
  p.add_argument('--data_file', default=None, help='override the path in config.json')
  a = p.parse_args()
  os.makedirs(a.out_dir, exist_ok=True)

  data, seqs, data_file = None, None, None
  for run in a.runs:
    out_path = os.path.join(a.out_dir, run + '.npz')
    if os.path.exists(out_path):
      print(f'{run}: exists, skipped', flush=True)
      continue
    run_dir = os.path.join(a.ckpt_root, run)
    opts = load_opts(os.path.join(run_dir, 'config.json'), a.data_file)
    assert opts.fs_relabel == 0 and opts.data_type == 'file'
    if data is None or opts.data_file != data_file:
      data_file = opts.data_file
      data = main_utils.get_data_from_opts(opts)
      n_classes, n_ex = opts.class_split[0], opts.exemplar_split[0]
      seqs = make_sequences(n_classes, n_ex, opts.train_context_len, a.per_class, a.seed)
      print(f'data {data.shape}, {seqs[0].shape[0]} test sequences '
            f'({a.per_class} per class, {n_classes} classes)', flush=True)
    assert (opts.class_split[0], opts.exemplar_split[0]) == (n_classes, n_ex)

    ckpts = sorted(glob.glob(os.path.join(run_dir, 'checkpoints', '*.eqx')))
    if a.ckpts == 'final':
      ckpts = ckpts[-1:]
    template = ckpt_template(opts, data.shape[-1])
    fwd_fn = opto.make_fn_from_opts(opts)
    cls, ex, copy_pos = seqs
    keys = ['pure_acc', 'pure_prob', 'copy_acc', 'copy_ctx_acc', 'copy_prob']
    res = {k: [] for k in keys + ['wu_sv', 'wu_u', 'wu_bias', 'norm_w', 'norm_b', 'wue_sv',
                                  'wu_rownorm', 'wu_rownorm_res2']}
    iters = []
    for path in ckpts:
      t0 = time.time()
      model = eqx.tree_deserialise_leaves(path, template)['model']
      w = np.asarray(model.unembed.weight, dtype=np.float64)  # [C, D]
      u, s, _ = np.linalg.svd(w, full_matrices=False)
      res['wu_sv'].append(s.astype(np.float32))
      res['wu_u'].append(u[:, :3].astype(np.float32))
      res['wu_bias'].append(np.asarray(model.unembed.bias, dtype=np.float32))
      res['norm_w'].append(np.asarray(model.transformer.norm.weight, dtype=np.float32))
      res['norm_b'].append(np.asarray(model.transformer.norm.bias, dtype=np.float32))
      g = np.asarray(model.transformer.norm.weight, dtype=np.float64)
      res['wue_sv'].append(np.linalg.svd(w * g[None, :], compute_uv=False).astype(np.float32))
      res['wu_rownorm'].append(np.linalg.norm(w, axis=1).astype(np.float32))
      res['wu_rownorm_res2'].append(np.linalg.norm(u[:, 2:] * s[2:], axis=1).astype(np.float32))
      sums = {k: np.zeros(n_classes) for k in keys}
      key = jax.random.PRNGKey(0)
      for i in range(0, cls.shape[0], a.batch):
        c, e, pos = cls[i:i + a.batch], ex[i:i + a.batch], copy_pos[i:i + a.batch]
        x = data[c, e]
        y_copy = c.copy()
        y_copy[np.arange(len(c)), pos] = c[:, -1]
        key, k1, k2 = jax.random.split(key, 3)
        pure = main.eval_step(model, fwd_fn, x, jnp.asarray(c), k1)
        copy = main.eval_step(model, fwd_fn, x, jnp.asarray(y_copy), k2)
        q = c[:, -1]
        for k, v in [('pure_acc', pure['acc']), ('pure_prob', pure['prob']),
                     ('copy_acc', copy['acc']), ('copy_ctx_acc', copy['in_context_acc']),
                     ('copy_prob', copy['prob'])]:
          np.add.at(sums[k], q, np.asarray(v, dtype=float))
      it = int(os.path.basename(path).split('.')[0])
      iters.append(it)
      for k in keys:
        res[k].append(sums[k])
      n = cls.shape[0]
      head = lambda k: sums[k][:100].sum() / (100 * a.per_class)
      tail = lambda k: sums[k][-6400:].sum() / (6400 * a.per_class)
      print(f'{run} {it:>11d}: pure acc {sums["pure_acc"].sum() / n:.3f} '
            f'(top-100 {head("pure_acc"):.3f}, last-6400 {tail("pure_acc"):.3f}) | '
            f'copy acc {sums["copy_acc"].sum() / n:.3f} '
            f'(top-100 {head("copy_acc"):.3f}, last-6400 {tail("copy_acc"):.3f}) | '
            f'copy ctx acc {sums["copy_ctx_acc"].sum() / n:.3f} ({time.time() - t0:.1f}s)', flush=True)
    # Write to a temporary file, then rename: a run stopped mid-write leaves no partial .npz,
    # which a restart would otherwise skip as finished.
    tmp = out_path + '.part'
    with open(tmp, 'wb') as f:
      np.savez_compressed(f, iters=np.array(iters), count=np.full(n_classes, a.per_class),
                          **{k: np.array(v) for k, v in res.items()})
    os.replace(tmp, out_path)


if __name__ == '__main__':
  main_cli()
