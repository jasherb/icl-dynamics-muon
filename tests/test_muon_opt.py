"""Tests for the routed Muon optimizer and the project logging changes.

Run from the repo root:  python -m pytest -q tests
"""
import json
import os

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import models
import muon_opt


D, H, C, F = 64, 8, 100, 32


def small_model(seed=0, num_classes=C):
  return models.SequenceClassifier(
    example_shape=(F,), example_type='file', num_classes=num_classes, embed_dim=D,
    key=jax.random.PRNGKey(seed), depth=2, num_heads=H, mlp_ratio=None, causal=True,
    pos_embedding_type='ape', sin_time=10000.0, norm_layer=eqx.nn.LayerNorm)


def labels_by_path(model, attn, readout):
  return dict(muon_opt.describe_labels(muon_opt.label_params(model, attn, readout)))


# ---------------------------------------------------------------- routing

def test_routing_groups():
  m = small_model()
  none = labels_by_path(m, False, False)
  assert set(none.values()) == {'adam'}

  attn = labels_by_path(m, True, False)
  muon_paths = {p: l for p, l in attn.items() if l != 'adam'}
  assert muon_paths == {
    '.transformer.blocks[0].attn.qkv.weight': 'muon_qkv',
    '.transformer.blocks[0].attn.proj.weight': 'muon',
    '.transformer.blocks[1].attn.qkv.weight': 'muon_qkv',
    '.transformer.blocks[1].attn.proj.weight': 'muon',
  }

  readout = labels_by_path(m, False, True)
  assert {p for p, l in readout.items() if l != 'adam'} == {'.unembed.weight'}

  both = labels_by_path(m, True, True)
  assert sum(l != 'adam' for l in both.values()) == 5
  # embeddings, biases, norms, positional embeddings always stay on Adam
  for p in ['.label_embed.weight', '.example_embed.weight', '.example_embed.bias',
            '.unembed.bias', '.pos_embed.weight', '.transformer.norm.weight']:
    assert both[p] == 'adam', p


# ---------------------------------------------------------------- Adam equivalence

def test_all_adam_routing_is_bitwise_adam():
  m = small_model()
  params = eqx.filter(m, eqx.is_array)
  routed, _ = muon_opt.make_routed_optimizer(m, lr=1e-3, muon_attn=False, muon_readout=False)
  adam = optax.adam(1e-3)
  s1, s2 = routed.init(params), adam.init(params)
  key = jax.random.PRNGKey(1)
  for _ in range(20):
    key, k = jax.random.split(key)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    ks = jax.random.split(k, len(leaves))
    grads = jax.tree_util.tree_unflatten(treedef, [jax.random.normal(kk, l.shape) for kk, l in zip(ks, leaves)])
    u1, s1 = routed.update(grads, s1, params)
    u2, s2 = adam.update(grads, s2, params)
    for a, b in zip(jax.tree_util.tree_leaves(u1), jax.tree_util.tree_leaves(u2)):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------- Newton-Schulz

@pytest.mark.parametrize('shape', [(64, 64), (192, 64), (64, 512), (1000, 64)])
def test_newton_schulz_orthogonalizes(shape):
  G = jax.random.normal(jax.random.PRNGKey(0), shape)
  O = np.asarray(muon_opt.newton_schulz5(G))
  s = np.linalg.svd(O, compute_uv=False)
  # The tuned quintic iteration maps singular values into roughly [0.7, 1.2], not exactly 1.
  # Very small singular values (random square matrices have some near 0) are not fully
  # lifted in 5 steps, so we check the bulk rather than the minimum.
  assert s.max() < 1.5, s.max()
  assert np.mean((s > 0.5) & (s < 1.5)) > 0.9, s
  # Direction close to the exact polar factor U V^T
  U, _, Vt = np.linalg.svd(np.asarray(G), full_matrices=False)
  polar = U @ Vt
  cos = np.sum(O * polar) / (np.linalg.norm(O) * np.linalg.norm(polar))
  assert cos > 0.95, cos


def test_newton_schulz_scale_invariant():
  G = jax.random.normal(jax.random.PRNGKey(3), (64, 64))
  np.testing.assert_allclose(np.asarray(muon_opt.newton_schulz5(G)),
                             np.asarray(muon_opt.newton_schulz5(37.0 * G)), atol=1e-5)


def test_qkv_blocks_orthogonalized_separately():
  g = jax.random.normal(jax.random.PRNGKey(4), (3 * D, D))
  tx = muon_opt.scale_by_muon(num_blocks=3, nesterov=False, beta=0.0)
  u, _ = tx.update(g, tx.init(g))
  scale = 0.2 * np.sqrt(D)
  for j in range(3):
    blk = g[j * D:(j + 1) * D]
    np.testing.assert_allclose(np.asarray(u[j * D:(j + 1) * D]),
                               scale * np.asarray(muon_opt.newton_schulz5(blk)), atol=1e-5)


@pytest.mark.parametrize('shape', [(64, 64), (12984, 64)])
def test_update_rms_matches_adam_scale(shape):
  # RMS-matched Muon: update RMS ~ rms_scale (0.2) times the RMS of the NS singular values
  # (about 0.7-1.0), independent of shape.
  g = jax.random.normal(jax.random.PRNGKey(5), shape)
  tx = muon_opt.scale_by_muon(num_blocks=1, nesterov=False, beta=0.0)
  u, _ = tx.update(g, tx.init(g))
  rms = float(jnp.sqrt(jnp.mean(u ** 2)))
  assert 0.12 < rms < 0.26, rms


def test_momentum_accumulates():
  g = jax.random.normal(jax.random.PRNGKey(6), (64, 64))
  tx = muon_opt.scale_by_muon(beta=0.95)
  st = tx.init(g)
  _, st = tx.update(g, st)
  _, st = tx.update(g, st)
  np.testing.assert_allclose(np.asarray(st.mu), (1 - 0.95 ** 2) * np.asarray(g), rtol=1e-5)


# ---------------------------------------------------------------- end-to-end

def make_fake_data(path, n_classes=40, n_ex=4, dim=F, seed=0):
  rng = np.random.default_rng(seed)
  with h5py.File(path, 'w') as f:
    f.create_dataset('resnet18/224/feat', data=rng.normal(size=(n_classes, n_ex, dim)).astype(np.float32))


def make_args(tmp_path, run, extra):
  """Command-line arguments for a tiny main.py run on fake data (also used by test_preempt.py)."""
  data = str(tmp_path / 'fake.h5')
  if not os.path.exists(data):
    make_fake_data(data)
  args = ['--raw_name', '--base_folder', str(tmp_path / 'runs'), '--run', run, '--suppress_output',
          '--data_type', 'file', '--data_file', data,
          '--pos_embedding_type', 'ape', '--depth', '2', '--d_model', '64', '--num_heads', '8',
          '--init_seed', '5', '--train_seed', '2',
          '--mixing_coeffs', '1.0', '--pt_burstiness', '1', '--train_context_len', '2', '--fs_relabel', '0',
          '--class_split', '32', '0', '8', '--exemplar_split', '4', '0', '0',
          '--train_iters', '3200', '--eval_every', '640', '--eval_iters', '200', '--eval_bs', '100',
          '--lr', '0.001',
          '--pe_names', 'train_eval', 'iwl_copy_avail', 'flip_icl', 'icl', 'pure_iwl',
          '--pe_classes', 'train', 'train', 'train', 'train', 'train',
          '--pe_exemplars', 'train', 'train', 'train', 'train', 'train',
          '--pe_burstiness', '1', '0', '1', '1', '0',
          '--pe_fs_relabel_scheme', 'None', 'None', 'flip', '01', 'None',
          '--pe_no_support', '0', '1', '0', '0', '1',
          '--pe_unique_rest', '0', '1', '0', '0', '1',
          '--pe_assign_query_label_random', '0', '1', '0', '0', '0'] + extra
  return args


def run_main(tmp_path, run, extra, return_status=False):
  import main
  import main_utils
  import opto
  parser = main_utils.create_parser()
  opto.add_args_to_parser(parser)
  opts = parser.parse_args(make_args(tmp_path, run, extra))
  status = main.run_with_opts(opts)
  if return_status:
    return status
  return h5py.File(str(tmp_path / 'runs' / run / 'log.h5'), 'r')


def test_end_to_end_adam_vs_routed_identical(tmp_path):
  a = run_main(tmp_path, 'adam', ['--optimizer', 'adam'])
  b = run_main(tmp_path, 'routed_off', ['--optimizer', 'muon_routed'])
  np.testing.assert_array_equal(a['train_loss'][:], b['train_loss'][:])
  np.testing.assert_array_equal(a['icl/acc'][:], b['icl/acc'][:])


def test_end_to_end_muon_with_project_logging(tmp_path):
  f = run_main(tmp_path, 'mm', ['--optimizer', 'muon_routed', '--muon_attn', '--muon_readout',
                               '--log_means_only', '--log_mech'])
  n_eval = f['eval_iter'].shape[0]
  assert n_eval == 6  # 0, 640, ..., 2560 and the final eval
  assert f['icl/acc'].shape == (n_eval,)
  assert f['train_loss'].shape == (n_eval - 1,) or f['train_loss'].shape == (n_eval,)
  assert f['mech/flip_icl/l2_ind'].shape == (n_eval, H)
  assert f['mech/icl/l1_prev'].shape == (n_eval, H)
  assert f['weights/unembed/srank'].shape == (n_eval,)
  assert np.all(np.isfinite(f['train_loss'][:]))
  # Muon actually changed training relative to Adam
  g = run_main(tmp_path, 'adam2', ['--optimizer', 'adam', '--log_means_only'])
  assert not np.allclose(f['train_loss'][:], g['train_loss'][:])


def test_should_early_stop_logic():
  import main
  class O:  # minimal opts (cases below were written for a floor of 0.5)
    early_stop_patience = 300
    early_stop_min_peak = 0.6
    early_stop_chance = 0.5
  hist = [(0, 0.5), (100, 0.7), (200, 0.9), (300, 0.8), (400, 0.65), (500, 0.6), (600, 0.55)]
  # peak 0.9 -> threshold 0.7; first below at 400; 600-400 = 200 < 300
  assert not main.should_early_stop(hist, O)
  hist.append((700, 0.55))
  assert main.should_early_stop(hist, O)
  # never reached min peak -> never stop
  assert not main.should_early_stop([(i * 100, 0.55) for i in range(20)], O)
  # recovered above threshold, then fell again: the clock restarts at the second crossing
  hist2 = [(0, 0.5), (100, 0.9), (200, 0.6), (300, 0.8), (400, 0.6)]
  assert not main.should_early_stop(hist2, O)
  hist2 += [(500, 0.55), (600, 0.55)]
  assert not main.should_early_stop(hist2, O)   # 600 - 400 = 200 < 300
  hist2 += [(700, 0.55)]
  assert main.should_early_stop(hist2, O)       # 700 - 400 = 300


# ---------------------------------------------------------------- sampler speed fix

def _reference_constant_burst(key, classes, class_distr, num_seqs, context_len, burstiness,
                              distractor=True, no_support=False, unique_rest=False):
  """Original (pre-change) sampler, using jnp.eye; kept here to check bitwise equality."""
  import samplers
  num_classes = len(classes)
  class_distr = class_distr / jnp.sum(class_distr)
  query_key, distractor_key, rest_key, shuffle_key = jax.random.split(key, 4)
  query = jax.random.categorical(query_key, jnp.log(class_distr), shape=(1, num_seqs))
  mask = jnp.ones((num_seqs, num_classes)) - jnp.eye(num_classes)[query[0]]
  left_to_sample = context_len - burstiness
  def _sample_masked(k, m, n=1):
    new_probs = class_distr[None, :] * m
    new_probs = new_probs / jnp.sum(new_probs, axis=1)[:, None]
    return jax.random.categorical(k, jnp.log(new_probs), shape=(n, num_seqs))
  if burstiness > 0 and distractor:
    distractors = _sample_masked(distractor_key, mask)
    mask -= jnp.eye(num_classes)[distractors[0]]
    left_to_sample -= burstiness
  if no_support:
    context = _sample_masked(rest_key, mask, n=left_to_sample)
  else:
    context = jax.random.categorical(rest_key, jnp.log(class_distr), shape=(left_to_sample, num_seqs))
  context_type = jnp.ones((left_to_sample, num_seqs), dtype=int) * samplers.ItemType.OTHER
  if burstiness > 0:
    context = jnp.concatenate([context, jnp.broadcast_to(query, (burstiness, num_seqs))])
    context_type = jnp.concatenate([context_type, jnp.ones((burstiness, num_seqs), dtype=int) * samplers.ItemType.BURSTY])
    if distractor:
      context = jnp.concatenate([context, jnp.broadcast_to(distractors, (burstiness, num_seqs))])
      context_type = jnp.concatenate([context_type, jnp.ones((burstiness, num_seqs), dtype=int) * samplers.ItemType.DISTRACTOR])
    context = jax.random.permutation(shuffle_key, context, axis=0, independent=True)
    context_type = jax.random.permutation(shuffle_key, context_type, axis=0, independent=True)
  return {'class_idxs': classes[jnp.concatenate([context, query]).T],
          'idx_types': jnp.concatenate([context_type, jnp.ones((1, num_seqs), dtype=int) * samplers.ItemType.QUERY]).T}


@pytest.mark.parametrize('cfg', [dict(context_len=2, burstiness=1), dict(context_len=2, burstiness=0, no_support=True),
                                 dict(context_len=8, burstiness=3), dict(context_len=4, burstiness=1, no_support=True)])
@pytest.mark.parametrize('zipf', [0.0, 1.0])
def test_sampler_change_is_bitwise_identical(cfg, zipf):
  import samplers
  n = 1000
  classes = jnp.arange(n)
  distr = 1.0 / jnp.arange(1, n + 1) ** zipf
  key = jax.random.PRNGKey(0)
  for _ in range(20):
    key, k = jax.random.split(key)
    new = samplers.get_constant_burst_seq_idxs(k, classes, distr, 32, **cfg)
    old = _reference_constant_burst(k, classes, distr, 32, **cfg)
    np.testing.assert_array_equal(np.asarray(new['class_idxs']), np.asarray(old['class_idxs']))
    np.testing.assert_array_equal(np.asarray(new['idx_types']), np.asarray(old['idx_types']))


def test_early_stop_defaults_use_in_context_acc():
  import main_utils
  p = main_utils.create_parser()
  o = p.parse_args([])
  assert o.early_stop_metric == 'in_context_acc' and o.early_stop_chance == 0.5


def test_should_early_stop_floor_zero():
  import main
  class O:
    early_stop_patience = 300
    early_stop_min_peak = 0.6
    early_stop_chance = 0.0
  # peak 0.9 -> half-peak level 0.45. Sitting at 0.6 must NOT stop (it would with floor 0.5).
  hist = [(0, 0.0), (100, 0.9)] + [(100 * k, 0.6) for k in range(2, 12)]
  assert not main.should_early_stop(hist, O)
  hist += [(1200, 0.4), (1300, 0.3), (1400, 0.2), (1500, 0.1)]
  assert main.should_early_stop(hist, O)  # below 0.45 since 1200, now 1500
