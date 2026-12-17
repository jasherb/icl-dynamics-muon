"""Muon with per-parameter-group routing, for the attention x readout (2x2) design.

Parameter groups (see muon_icl/README.md):
  * attention ("circuit"): the fused QKV weight and the output projection of every layer.
  * readout ("memory"):    the unembedding matrix W_U (num_classes x d_model).
  * everything else (embeddings, biases, LayerNorm, positional embeddings): always Adam.

Each group is optimized by Muon or Adam depending on --muon_attn / --muon_readout.

Muon update for a matrix W (m x n), following Jordan et al. (2024) and the RMS-matched scaling
of Liu et al. (2025, Eq. 4):
    mu_t = beta * mu_{t-1} + (1 - beta) * G_t
    U_t  = (1 - beta) * G_t + beta * mu_t            (Nesterov; or U_t = mu_t)
    O_t  = NewtonSchulz5(U_t)  ~=  U V^T             (where U_t = U S V^T)
    W_t  = W_{t-1} - lr * rms_scale * sqrt(max(m, n)) * O_t
The fused QKV weight (3d x d) is orthogonalized as three separate d x d blocks (Q, K, V).

The Adam group uses exactly optax.adam(lr), so with both flags off this optimizer is
numerically identical to the repo's `--optimizer adam` (checked in tests/test_muon_opt.py).
"""
import re
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

NS_COEFFS = (3.4445, -4.7750, 2.0315)

QKV_PATTERN = re.compile(r'\.attn\.qkv\.weight$')
PROJ_PATTERN = re.compile(r'\.attn\.proj\.weight$')
READOUT_PATH = '.unembed.weight'


def newton_schulz5(G, steps=5, eps=1e-7):
  """Approximate orthogonalization U S V^T -> U S' V^T with S' ~ 1 (batched over leading dims).

  Same iteration as Jordan et al.'s reference implementation, but in float32.
  """
  a, b, c = NS_COEFFS
  X = G.astype(jnp.float32)
  transpose = X.shape[-2] > X.shape[-1]
  if transpose:
    X = jnp.swapaxes(X, -1, -2)
  X = X / (jnp.linalg.norm(X, axis=(-2, -1), keepdims=True) + eps)
  for _ in range(steps):
    A = X @ jnp.swapaxes(X, -1, -2)
    B = b * A + c * (A @ A)
    X = a * X + B @ X
  if transpose:
    X = jnp.swapaxes(X, -1, -2)
  return X


class MuonState(NamedTuple):
  mu: optax.Updates


def scale_by_muon(num_blocks=1, beta=0.95, nesterov=True, ns_steps=5, rms_scale=0.2):
  """Muon direction (without the -lr factor). Every leaf must be a 2D matrix.

  num_blocks: split each matrix's rows into this many equal blocks and orthogonalize each
    block separately (3 for a fused QKV weight).
  """

  def init_fn(params):
    return MuonState(mu=jax.tree_util.tree_map(jnp.zeros_like, params))

  def orthogonalize(g, m):
    u = (1.0 - beta) * g + beta * m if nesterov else m
    rows, cols = u.shape
    assert rows % num_blocks == 0, (u.shape, num_blocks)
    ub = u.reshape(num_blocks, rows // num_blocks, cols)
    o = newton_schulz5(ub, steps=ns_steps)
    bm, bn = ub.shape[-2:]
    o = o * (rms_scale * jnp.sqrt(float(max(bm, bn))))
    return o.reshape(rows, cols).astype(g.dtype)

  def update_fn(updates, state, params=None):
    del params
    mu = jax.tree_util.tree_map(lambda m, g: beta * m + (1.0 - beta) * g, state.mu, updates)
    new_updates = jax.tree_util.tree_map(orthogonalize, updates, mu)
    return new_updates, MuonState(mu=mu)

  return optax.GradientTransformation(init_fn, update_fn)


def label_params(model, muon_attn: bool, muon_readout: bool):
  """Pytree of labels in {'adam', 'muon', 'muon_qkv'} matching eqx.filter(model, eqx.is_array)."""
  params = eqx.filter(model, eqx.is_array)

  def lab(path, leaf):
    s = jax.tree_util.keystr(path)
    if muon_attn and QKV_PATTERN.search(s):
      assert leaf.ndim == 2 and leaf.shape[0] == 3 * leaf.shape[1], (s, leaf.shape)
      return 'muon_qkv'
    if muon_attn and PROJ_PATTERN.search(s):
      assert leaf.ndim == 2, (s, leaf.shape)
      return 'muon'
    if muon_readout and s == READOUT_PATH:
      assert leaf.ndim == 2, (s, leaf.shape)
      return 'muon'
    return 'adam'

  return jax.tree_util.tree_map_with_path(lab, params)


def route_by_label(transforms, labels):
  """Apply transforms[label] to the leaves carrying that label.

  Equivalent to optax.multi_transform, but works on the flattened leaf list. We do not use
  multi_transform because equinox Modules are callable, and optax treats any callable
  labels/mask tree as a function and calls it.
  Leaf order comes from jax.tree_util.tree_leaves, which is identical for the params, the
  updates and the labels tree (all are eqx.filter(model, eqx.is_array)-shaped).
  """
  leaf_labels = jax.tree_util.tree_leaves(labels)
  groups = sorted(set(leaf_labels))
  idx = {g: [i for i, l in enumerate(leaf_labels) if l == g] for g in groups}

  def init_fn(params):
    leaves = jax.tree_util.tree_leaves(params)
    assert len(leaves) == len(leaf_labels), (len(leaves), len(leaf_labels))
    return {g: transforms[g].init([leaves[i] for i in idx[g]]) for g in groups}

  def update_fn(updates, state, params=None):
    u_leaves, treedef = jax.tree_util.tree_flatten(updates)
    assert len(u_leaves) == len(leaf_labels), (len(u_leaves), len(leaf_labels))
    p_leaves = None if params is None else jax.tree_util.tree_leaves(params)
    new_leaves = list(u_leaves)
    new_state = {}
    for g in groups:
      sub_u = [u_leaves[i] for i in idx[g]]
      sub_p = None if p_leaves is None else [p_leaves[i] for i in idx[g]]
      out, new_state[g] = transforms[g].update(sub_u, state[g], sub_p)
      for j, i in enumerate(idx[g]):
        new_leaves[i] = out[j]
    return jax.tree_util.tree_unflatten(treedef, new_leaves), new_state

  return optax.GradientTransformation(init_fn, update_fn)


def make_routed_optimizer(model, lr, muon_attn, muon_readout, beta=0.95, nesterov=True,
                          ns_steps=5, rms_scale=0.2):
  labels = label_params(model, muon_attn, muon_readout)
  muon_kwargs = dict(beta=beta, nesterov=nesterov, ns_steps=ns_steps, rms_scale=rms_scale)
  transforms = {
    'adam': optax.adam(learning_rate=lr),
    'muon': optax.chain(scale_by_muon(num_blocks=1, **muon_kwargs),
                        optax.scale_by_learning_rate(lr)),
    'muon_qkv': optax.chain(scale_by_muon(num_blocks=3, **muon_kwargs),
                            optax.scale_by_learning_rate(lr)),
  }
  return route_by_label(transforms, labels), labels


def describe_labels(labels):
  """Human-readable list of (path, label) for logging."""
  flat = jax.tree_util.tree_flatten_with_path(labels)[0]
  return [(jax.tree_util.keystr(p), l) for p, l in flat]
