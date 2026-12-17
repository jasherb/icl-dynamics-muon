"""Mechanism and weight metrics logged during training (Muon x ICL project).

Token layout for context length C (here C = 2):
  x_1, y_1, x_2, y_2, ..., x_C, y_C, x_q   ->  label tokens at positions 1, 3, ..., 2C-1;
                                              query at position 2C.

Attention metrics (averaged over the evaluator's sequences, reported per head):
  * l1_prev[h]   : layer-1 attention from each label token to the exemplar right before it
                   (previous-token head signature), averaged over label tokens.
  * l2_to_icl[h] : layer-2 attention from the query to the label token whose value equals the
                   target label y_q. On `flip_icl` and `icl` data this is the label paired with
                   the context exemplar of the query's class, i.e. the ICL-consistent token.
  * l2_ind[h]    : l2_to_icl minus attention to the other context label tokens
                   ("induction strength", Singh et al. 2025). On flip data, positive = ICL head,
                   negative = head copying the query's true-class label (CIWL).

Weight metrics for each matrix: Frobenius norm, spectral norm, stable rank ||W||_F^2/||W||_2^2.
"""
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp


@eqx.filter_jit
def attention_stats(model, fwd_fn, x, y, key):
  keys = jax.random.split(key, x.shape[0])
  r = jax.vmap(partial(fwd_fn, model=model))(x=x, y=y, key=keys)
  blocks = r['transformer_output']['block_outputs']
  a1 = blocks[0]['attn_output']['attn_scores'][:, 0]   # [B, H, N, N]
  a2 = blocks[-1]['attn_output']['attn_scores'][:, 0]  # [B, H, N, N]

  C = y.shape[1] - 1
  label_pos = 2 * jnp.arange(C) + 1
  query_pos = 2 * C

  l1_prev = a1[:, :, label_pos, label_pos - 1].mean(axis=-1)          # [B, H]

  q_to_labels = a2[:, :, query_pos, :][:, :, label_pos]               # [B, H, C]
  is_icl = (y[:, :C] == y[:, C:C + 1]).astype(jnp.float32)[:, None, :]  # [B, 1, C]
  l2_to_icl = (q_to_labels * is_icl).sum(-1)
  l2_to_other = (q_to_labels * (1.0 - is_icl)).sum(-1)
  return {
    'l1_prev': l1_prev.mean(0),
    'l2_to_icl': l2_to_icl.mean(0),
    'l2_ind': (l2_to_icl - l2_to_other).mean(0),
  }


def _matrix_stats(W):
  s = jnp.linalg.svd(W.astype(jnp.float32), compute_uv=False)
  fro2 = jnp.sum(s ** 2)
  return {'fro': jnp.sqrt(fro2), 'spec': s[0], 'srank': fro2 / (s[0] ** 2 + 1e-12)}


@eqx.filter_jit
def weight_stats(model):
  out = {}
  for l, block in enumerate(model.transformer.blocks):
    qkv = block.attn.qkv.weight
    d = qkv.shape[1]
    for j, name in enumerate(['q', 'k', 'v']):
      out[f'L{l}_{name}'] = _matrix_stats(qkv[j * d:(j + 1) * d])
    out[f'L{l}_o'] = _matrix_stats(block.attn.proj.weight)
  out['unembed'] = _matrix_stats(model.unembed.weight)
  out['label_embed'] = _matrix_stats(model.label_embed.weight)
  out['example_embed'] = _matrix_stats(model.example_embed.weight)
  return out


def append_row(results, addr, value):
  """Append one row to an h5 dataset, creating it (resizable along axis 0) if needed."""
  import numpy as np
  value = np.asarray(value)
  if addr in results:
    results[addr].resize(results[addr].shape[0] + 1, axis=0)
    results[addr][-1] = value
  else:
    results.create_dataset(addr, data=value[None], maxshape=(None,) + value.shape)


def log_time_and_memory(results):
  """Wall-clock time and device-memory peak at each eval (for ms/step and memory reports).
  Under time/ so that log comparisons can skip them."""
  import time
  import jax
  import numpy as np
  append_row(results, 'time/wall', np.float64(time.time()))
  try:
    stats = jax.devices()[0].memory_stats() or {}
  except Exception:
    stats = {}
  append_row(results, 'time/peak_bytes', np.int64(stats.get('peak_bytes_in_use', -1)))
