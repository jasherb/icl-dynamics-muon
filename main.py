'''
This file contains code for training models. It relies on main_utils.py
for argparse options. It constructs training and evaluation data iterators,
creates a model (supporting loading from checkpoint logic), and trains the
model. Evaluations are run throughout training and checkpoints are saved.

It also factors in any optogenetic clamps that may be used throughout training.
See artificial_optogenetics_guide.md and opto.py for more details.
'''

from typing import Any
from typing import Sequence
from typing import Generator
from typing import List
from typing import Tuple
from jax import Array
from nptyping import NDArray
from nptyping import Floating

import argparse
from functools import partial
from time import time
import os
import sys
import json
from datetime import datetime
import pdb

import numpy as np
import h5py as h5
import pickle as pkl

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

import samplers
import main_utils
import opto
import project_metrics
import preempt


ALL_TRAIN_METRICS = ['loss', 'grad_norm', 'grad_batch_stddev']


def smart_index(arr_maybe_none, i, default):
  if arr_maybe_none is None:
    return default
  elif isinstance(arr_maybe_none, str):
    return arr_maybe_none
  else:
    return arr_maybe_none[i]


def accuracy(pred_y: Array, y: Array) -> Array:
  predicted_class = jnp.argmax(pred_y, axis=-1)
  return predicted_class == y


def ce(pred_y: Array, y: Array) -> Array:
  pred_y = jax.nn.log_softmax(pred_y, axis=-1)
  num_classes = pred_y.shape[-1]
  onehot_y = jax.nn.one_hot(y, num_classes)
  return -jnp.sum(pred_y * onehot_y, axis=-1)


# Uncomment this jit if looking to microbatch
# @eqx.filter_jit
# Remember that this only yields the grad w.r.t. first positional arg!
@eqx.filter_value_and_grad
def compute_loss(
  model: eqx.Module,
  fwd_fn,
  weight_decay: float,
  x: Array, 
  y: Array, 
  keys: Array
) -> Array:
  pred_y = jax.vmap(partial(fwd_fn, model=model))(x=x, y=y, key=keys)['out']
  query_ce = ce(pred_y[:, -1, :], y[:, -1])
  # Hacky, but prevents nan'ing gradients of 0 (which biases are initialized too)
  weight_norm = jnp.sum(jnp.stack(jax.tree_map(lambda x: jnp.linalg.norm(jnp.where(x != 0, x, 0)), jax.tree_leaves(eqx.filter(model, eqx.is_array)))))
  return query_ce.mean() + weight_decay * weight_norm


# Comment this jit if looking to microbatch
@eqx.filter_jit
def train_step(
  model: eqx.Module,
  fwd_fn,
  optimizer: optax.GradientTransformation,
  opt_state: Array,
  microbs: int,
  weight_decay: float,
  x: Array,
  y: Array,
  key: Array,
) -> Tuple[Array, eqx.Module, Array]:
  keys = jax.random.split(key, x.shape[0])

  losses = []
  grads = []
  lengths = []
  for i in range(0, x.shape[0], microbs):
    use_x = x[i:i+microbs]
    use_y = y[i:i+microbs]
    use_keys = keys[i:i+microbs]
    # For some reason using keywords for the argument on the next line breaks things
    # I think it has to do with how equinox implements the value_and_grad wrapper
    # Namely, it "priveleges" 'x' I think
    mini_loss, mini_grad = compute_loss(model, fwd_fn, weight_decay, use_x, use_y, use_keys)
    losses.append(mini_loss)
    grads.append(mini_grad)

  loss = jnp.mean(jnp.array(losses))
  avg_fn = lambda *args: jnp.mean(jnp.array(args),axis=0)
  norm_fn = lambda model_like: jnp.sqrt(jnp.sum(jnp.array([jnp.sum(arr) for arr in jax.tree_util.tree_flatten(model_like)[0]])))

  grad = jax.tree_map(avg_fn, *grads)
  grad_norm = norm_fn(jax.tree_map(lambda x: x**2, grad))
  grads_dev = [jax.tree_map(lambda x,y: (x-y)**2, g, grad) for g in grads]
  grad_batch_var = jax.tree_map(avg_fn, *grads_dev)
  grad_batch_stddev = norm_fn(grad_batch_var)

  update, opt_state = optimizer.update(grad, opt_state)
  model = eqx.apply_updates(model, update)
  # Make sure that ALL_TRAIN_METRICS is correspondingly updated
  # if more metrics are added to this function
  return {'loss': loss, 'grad_norm': grad_norm, 'grad_batch_stddev': grad_batch_stddev}, model, opt_state


def make_multi_step(sample_fn, fwd_fn, optimizer, microbs, weight_decay, n_steps, unroll=1):
  """n_steps training steps in one compiled call (lax.scan). Project addition for machines where
  per-step Python dispatch is the bottleneck (e.g. a GPU shared with CPU-heavy jobs). Each scan
  iteration does exactly what one iteration of the main loop does: split both seeds, sample a
  batch, train_step. Returns (metrics with a leading n_steps axis, model, opt_state, seeds).

  sample_fn(key, data) is the unjitted sampler; `data` (the feature array) is passed as an
  argument rather than closed over, so it is not compiled into the program as a constant
  (which made every compiled program, and the compile cache entry, ~0.5 GB larger)."""
  @eqx.filter_jit
  def multi_step(model, opt_state, train_data_seed, train_model_seed, data):
    params, static = eqx.partition(model, eqx.is_array)

    def body(carry, _):
      params, opt_state, data_seed, model_seed = carry
      data_seed, current_data_seed = jax.random.split(data_seed)
      batch = sample_fn(current_data_seed, data)
      model_seed, current_model_seed = jax.random.split(model_seed)
      metrics, new_model, opt_state = train_step(model=eqx.combine(params, static),
                                                 fwd_fn=fwd_fn,
                                                 optimizer=optimizer,
                                                 opt_state=opt_state,
                                                 microbs=microbs,
                                                 weight_decay=weight_decay,
                                                 x=batch['examples'],
                                                 y=batch['labels'],
                                                 key=current_model_seed)
      return (eqx.filter(new_model, eqx.is_array), opt_state, data_seed, model_seed), metrics

    carry, metrics = jax.lax.scan(body, (params, opt_state, train_data_seed, train_model_seed),
                                  None, length=n_steps, unroll=unroll)
    params, opt_state, train_data_seed, train_model_seed = carry
    return metrics, eqx.combine(params, static), opt_state, train_data_seed, train_model_seed
  return multi_step


def flat_metric(values):
  """A train-metric list (scalars from single steps and/or arrays from multi-steps) as 1-D floats."""
  values = jax.device_get(values)
  if len(values) == 0:
    return np.zeros((0,))
  return np.concatenate([np.atleast_1d(np.asarray(v, dtype=float)) for v in values])


@eqx.filter_jit
def eval_step(
  model: eqx.Module, 
  fwd_fn,
  x: Array, 
  y: Array, 
  key: Array
) -> Tuple[Array, Array]:

  keys = jax.random.split(key, x.shape[0])
  pred_y = jax.vmap(partial(fwd_fn, model=model))(x=x, y=y, key=keys)['out']

  in_context_mask = jnp.sum(jax.nn.one_hot(y[:, :-1], pred_y.shape[-1]), axis=1) > 0

  # We don't care about non-final sequence outputs from hereon out
  y = y[:, -1]
  pred_y = pred_y[:, -1, :]

  loss = ce(pred_y, y)
  accs = accuracy(pred_y, y)
  prob_y = jax.nn.softmax(pred_y)

  output_prob = jnp.einsum('bc,bc->b', 
                            prob_y, 
                            jax.nn.one_hot(y, pred_y.shape[-1]))

  # mask out the logits for items that don't appear in context
  # by setting them to a very negative number
  in_context_pred_y = in_context_mask*pred_y - (1-in_context_mask)*1e20
  fsl_accs = accuracy(in_context_pred_y, y)
  fsl_output_prob = jnp.einsum('bc,bc->b', 
                                jax.nn.softmax(in_context_pred_y), 
                                jax.nn.one_hot(y, in_context_pred_y.shape[-1]))

  out_context_pred_y = (1-in_context_mask)*pred_y - in_context_mask*1e20
  out_context_accs = accuracy(out_context_pred_y, y)
  out_context_prob = jnp.einsum('bc,bc->b', 
                                jax.nn.softmax(out_context_pred_y), 
                                jax.nn.one_hot(y, out_context_pred_y.shape[-1]))

  use_context_prob = jnp.sum(in_context_mask*prob_y, axis=-1)

  return {'loss': loss, 
          'acc': accs, 
          'in_context_acc': fsl_accs, 
          'out_context_acc': out_context_accs,
          'prob': output_prob,
          'in_context_prob': fsl_output_prob,
          'out_context_prob': out_context_prob,
          'use_context_prob': use_context_prob}


def make_batched_fn(fn, batch_size):
  def batched_fn(model, x, y, key):
    total = x.shape[0]
    metrics = dict()
    seed = key
    for it in range(0, total, batch_size):
      seed, use = jax.random.split(seed)
      cap = min(it+batch_size, total)
      out = fn(model=model, x=x[it:cap], y=y[it:cap], key=use)
      for m in out:
        metrics.setdefault(m, []).append(out[m])
    for m in metrics:
      metrics[m] = jnp.concatenate(metrics[m])
    return metrics
  return batched_fn


def evaluate(
  model: eqx.Module,
  fwd_fn,
  key: Array,
  eval_data,
  eval_batch_size
):
  seeds = jax.random.split(key, len(eval_data))
  eval_fn = make_batched_fn(partial(eval_step, fwd_fn=fwd_fn), eval_batch_size)
  retval = dict()
  for seed, k in zip(seeds, eval_data):
    retval[k] = eval_fn(model, eval_data[k]['examples'], eval_data[k]['labels'], key=seed)
  return retval


def write_eval_to_log(results, out, opts, model, fwd_fn, eval_data, key):
  """Write one evaluation to log.h5 (project version of the original inline logging).

  Without --log_means_only this stores per-sequence arrays exactly like the original code.
  With it, only the mean of each metric is stored (1-D datasets).
  Returns {evaluator: {metric: mean}} (used for early stopping).
  """
  accs = {}
  for k in out:
    accs[k] = {m: float(jnp.mean(out[k][m])) for m in out[k]}
    for m in out[k]:
      if not opts.suppress_output:
        print(k, m, jnp.mean(out[k][m]))
      addr = '/'.join([k, m])
      if opts.log_means_only:
        project_metrics.append_row(results, addr, np.float32(jnp.mean(out[k][m])))
      elif addr in results:
        results[addr].resize(results[addr].shape[0] + 1, axis=0)
        results[addr][-1] = out[k][m]
      else:
        results.create_dataset(addr, data=jnp.broadcast_to(out[k][m], (1, len(out[k][m]))), maxshape=(None, len(out[k][m])))
  if opts.log_mech:
    for k in ['flip_icl', 'icl']:
      if k in eval_data:
        n = min(1000, eval_data[k]['examples'].shape[0])
        stats = project_metrics.attention_stats(model, fwd_fn, eval_data[k]['examples'][:n], eval_data[k]['labels'][:n], key)
        for s in stats:
          project_metrics.append_row(results, 'mech/{}/{}'.format(k, s), np.asarray(stats[s]))
    wstats = project_metrics.weight_stats(model)
    for name in wstats:
      for s in wstats[name]:
        project_metrics.append_row(results, 'weights/{}/{}'.format(name, s), np.float32(wstats[name][s]))
  return accs


def write_train_metrics_to_log(results, train_metrics, opts):
  if len(train_metrics['iter']) == 0:
    return
  for m in train_metrics:
    vals = flat_metric(train_metrics[m])
    if opts.log_means_only:
      # one value per eval interval: mean of the metric, and the last iteration
      vals = np.array([vals[-1] if m == 'iter' else vals.mean()])
    results['train_{}'.format(m)].resize(results['train_{}'.format(m)].shape[0] + len(vals), axis=0)
    results['train_{}'.format(m)][-len(vals):] = vals
    if not opts.suppress_output:
      print(m, vals[-1])
    train_metrics[m] = []


def should_early_stop(history, opts):
  """history: list of (iteration, accuracy). Stop if accuracy has been below its half-peak
  level, c + (peak - c)/2, for at least opts.early_stop_patience sequences after the peak.

  c = opts.early_stop_chance. The default metric is the `icl` evaluator's in_context_acc
  (argmax restricted to the two context labels), whose chance level is 0.5 both before ICL
  emerges and after it fades (the model then copies a context label at random).
  """
  chance = getattr(opts, 'early_stop_chance', 0.5)
  if opts.early_stop_patience is None or len(history) < 3:
    return False
  iters = np.array([h[0] for h in history])
  accs = np.array([h[1] for h in history])
  peak_idx = int(np.argmax(accs))
  peak = accs[peak_idx]
  if peak < opts.early_stop_min_peak:
    return False
  thresh = chance + 0.5 * (peak - chance)
  if accs[-1] > thresh:
    return False
  # start of the current (most recent) run of below-threshold evaluations after the peak
  j = len(accs) - 1
  while j - 1 > peak_idx and accs[j - 1] <= thresh:
    j -= 1
  t_half = iters[j]
  return (iters[-1] - t_half) >= opts.early_stop_patience


def run_with_opts(opts):
  """Returns 'preempted' if the run stopped on a stop request (resume file written), else None."""

  if getattr(opts, 'auto_resume', False):
    preempt.install_signal_handlers()  # early, so a stop during setup is not lost

  ### Process input opts ###

  if opts.config_from_file is not None:
    opts = main_utils.get_opts_from_json_file(opts.config_from_file)
    opts.config_from_file = None

  if opts.train_microbs is None:
    opts.train_microbs = opts.train_bs
  else:
    if opts.train_bs % opts.train_microbs > 0:
      print("WARNING: using microbatching. Make sure jitting is configured properly -- see comments in main.py")
      print('Setting train_bs to a multiple of train_microbs')
      new_bs = opts.train_microbs*((opts.train_bs//opts.train_microbs) + 1)
      print("Updating train_bs from {} to {}".format(opts.train_bs, new_bs))
      opts.train_bs = new_bs

  main_utils.check_opts(opts)

  if opts.disable_jit:
    print("Disabling jit")
    jax.config.update('jax_disable_jit', True)

  if opts.eval_sched is not None:
    opts.eval_every = None
    opts.eval_sched_file = None
  elif opts.eval_every is not None:
    opts.eval_sched = np.arange(0, opts.train_iters, opts.eval_every)
    opts.eval_every = None
  elif opts.eval_sched_file is not None:
    with open(opts.eval_sched_file, 'rb') as f:
      opts.eval_sched = pkl.load(f)
    opts.eval_sched_file = None
  # Sort and canonicalize for json
  opts.eval_sched = [int(x) for x in sorted(opts.eval_sched)]

  if opts.ckpt_sched is not None:
    opts.ckpt_every = None
    opts.ckpt_sched_file = None
  elif opts.ckpt_every is not None:
    opts.ckpt_sched = np.arange(0, opts.train_iters, opts.ckpt_every)
    opts.ckpt_every = None
  elif opts.ckpt_sched_file is not None:
    with open(opts.ckpt_sched_file, 'rb') as f:
      opts.ckpt_sched = pkl.load(f) 
    opts.ckpt_sched_file = None
  else:
    # If all ckpt opts are None, avoid checkpointing
    opts.ckpt_sched = np.array([opts.train_iters*2]).astype(int)
  # Sort and canonicalize for json
  opts.ckpt_sched = [int(x) for x in sorted(opts.ckpt_sched)]

  # Model output classes default logic
  if opts.model_output_classes is None:
    if opts.fs_relabel > 0:
      opts.model_output_classes = opts.fs_relabel
    else:
      opts.model_output_classes = opts.class_split[0]
    print("Defaulting model output classes to", opts.model_output_classes)

  # It's important to set all the defaults before saving the opts
  # For example, when loading a checkpoint, we want things like model output classes
  # to be filled in

  if opts.raw_name:
    run_name = opts.run
  else:
    run_name = '_'.join([datetime.now().strftime("%Y%m%d%H%M%S"), opts.run])

  run_folder = '/'.join([opts.base_folder, run_name])
  os.makedirs(run_folder, exist_ok=True)
  with open('/'.join([run_folder, 'config.json']), 'w') as f:
    json.dump(vars(opts), f, indent='\t')

  if opts.use_wandb:
    import wandb
    wandb.login()
    wandb.init(
      project="icl-transience", config=opts, name=opts.run, dir=opts.base_folder)
  
  opts.train_seed = jax.random.PRNGKey(opts.train_seed)
  opts.eval_seed = jax.random.PRNGKey(opts.eval_seed)

  if opts.ckpt_sched is not None:
    ckpt_folder = '/'.join([run_folder, 'checkpoints'])
    os.makedirs(ckpt_folder, exist_ok=True)
  else:
    opts.ckpt_sched = [2*opts.train_iters] # will never checkpoint

  ### Make train data sampler ###

  data = main_utils.get_data_from_opts(opts)

  splits = main_utils.get_splits_from_opts(opts, data.shape)

  zipf_ranks = jnp.arange(1, opts.class_split[0]+1, dtype=jnp.float32)
  zipf_probs = 1 / zipf_ranks**opts.zipf_alpha
  train_class_distr = zipf_probs / jnp.sum(zipf_probs)

  
  assert len(opts.pt_burstiness) == len(opts.mixing_coeffs)

  train_samplers = []
  assert len(opts.mixing_coeffs) > 0, "Must have at least 1 train sampler"
  for i in range(len(opts.mixing_coeffs)):
    train_samplers.append(partial(samplers.get_constant_burst_seq_idxs,
                                  classes=splits['class']['train'],
                                  class_distr=train_class_distr,
                                  num_seqs=opts.train_bs,
                                  context_len=opts.train_context_len, 
                                  burstiness=opts.pt_burstiness[i],
                                  distractor=smart_index(opts.pt_distract, i, 1),
                                  no_support=smart_index(opts.pt_no_support, i, 0),
                                  unique_rest=smart_index(opts.pt_unique_rest, i, 0)))
  train_class_sampler = partial(samplers.get_mixed_seq_idxs, 
                            mix_probabilities=jnp.array(opts.mixing_coeffs), 
                            mix_substrate_fns=train_samplers)

  train_exemplar_sampler = partial(
    samplers.get_exemplar_inds,
    allowed_inds=splits['exemplar']['train'],
    match_query_and_distractors=opts.match_query_and_distractors)
  # the below will now take in a key, and output a batch, all jitted up!
  train_sample_fn = samplers.make_data_sampler(
    train_class_sampler,
    train_exemplar_sampler,
    fs_relabel=splits['relabeling']['train'],
    noise_scale=opts.noise_scale_train,
    assign_query_label_random=opts.assign_query_label_random)
  train_data_sampler = jax.jit(partial(train_sample_fn, data=data))

  train_data_seed, train_model_seed = jax.random.split(opts.train_seed, 2)
  eval_data_seed, eval_model_seed = jax.random.split(opts.eval_seed, 2)

  ### Make eval data ###

  # We first make a sampler for each evaluator, 
  # then take one sample from it to use as our eval data
  # This allows us to re-use the machinery in samplers.py

  eval_data = {}
  if opts.load_eval_data is not None:
    for eval_file in opts.load_eval_data:
      # an evaluator is a mini dataset of sequences and labels
      print("loading some evaluators from file")
      eval_h5 = h5.File(eval_file, 'r')
      print("Found these eval sets in file:", eval_h5.keys())
      for k in eval_h5:
        if k in eval_data:
          raise ValueError("Found duplicate eval key. Behavior in this case is not defined")
        eval_data[k] = {'examples': jnp.array(eval_h5['/'.join([k, 'examples'])]),
                          'labels': jnp.array(eval_h5['/'.join([k, 'labels'])])}
      print("Loaded in file:", eval_h5.keys())
      eval_h5.close()

  eval_data_seeds = jax.random.split(eval_data_seed, len(opts.pe_names))
  for i, name in enumerate(opts.pe_names):
    if name in eval_data:
      print("ERROR: Found overlapping name of new evaluator with old evaluator from file! Please rename new evaluator or stop using file.")
      pdb.set_trace()

    assert name not in ['train', 'train_iter', 'eval_iter']

    classes = splits['class'][opts.pe_classes[i]]
    eval_class_sampler = partial(samplers.get_constant_burst_seq_idxs,
                                  classes=classes,
                                  class_distr=jnp.ones(len(classes))/len(classes),
                                  num_seqs=opts.eval_iters,
                                  context_len=smart_index(opts.pe_context_len, i, opts.train_context_len),
                                  burstiness=opts.pe_burstiness[i],
                                  distractor=smart_index(opts.pe_distract, i, 1),
                                  no_support=smart_index(opts.pe_no_support, i, 0),
                                  unique_rest=smart_index(opts.pe_unique_rest, i, 0))
    allowed_inds = splits['exemplar'][opts.pe_exemplars[i]]
    eval_exemplar_sampler = partial(
      samplers.get_exemplar_inds,
      allowed_inds=allowed_inds,
      match_query_and_distractors=opts.match_query_and_distractors)
    eval_data_sampler = samplers.make_data_sampler(
      eval_class_sampler,
      eval_exemplar_sampler,
      fs_relabel=splits['relabeling'][smart_index(opts.pe_fs_relabel_scheme, i, 'None')],
      noise_scale=smart_index(opts.pe_noise_scale, i, opts.noise_scale_train),
      assign_query_label_random=smart_index(opts.pe_assign_query_label_random, i, 0))
    eval_data[name] = eval_data_sampler(eval_data_seeds[i], data)

  if opts.save_eval_data is not None:
    fname = '/'.join([run_folder, opts.save_eval_data])
    print("Writing eval data to file:", fname)
    with h5.File(fname, 'w') as f:
      for k in eval_data:
        for s in eval_data[k]:
          f.create_dataset('/'.join([k,s]), data=eval_data[k][s])
    print("Done writing")


  ### Setup model and optimizer ###
  # Includes logic for loading from checkpoints

  fwd_fn_to_use = opto.make_fn_from_opts(opts)

  if opts.load_from_ckpt is not None:
    assert opts.load_from_ckpt_cfg is not None, "Must specify config for loading model checkpoint"
    print("Resetting config to checkpointed config")
    load_opts = main_utils.get_opts_from_json_file(opts.load_from_ckpt_cfg)
    model = main_utils.get_model_from_opts(load_opts)
  else:
    model = main_utils.get_model_from_opts(opts, input_shape=(data.shape[-1],))

  optimizer = main_utils.get_optimizer_from_opts(opts, model=model)
  opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

  start_iter = 0
  if opts.load_from_ckpt is not None:
    ckpt_fmt = {'iter': -1, 
                'seeds': {'eval_model_seed': eval_model_seed,
                          'train_data_seed': train_data_seed,
                          'train_model_seed': train_model_seed}, 
                'opt_state': opt_state,
                'model': model}
    ckpt = eqx.tree_deserialise_leaves(opts.load_from_ckpt, ckpt_fmt)

    start_iter = ckpt['iter']
    if not opts.no_load_seeds:
      eval_model_seed = ckpt['seeds']['eval_model_seed']
      train_data_seed = ckpt['seeds']['train_data_seed']
      train_model_seed = ckpt['seeds']['train_model_seed']
    if not opts.no_load_opt_state:
      opt_state = ckpt['opt_state']
    model = ckpt['model']

  log_path = '/'.join([run_folder, 'log.h5'])
  resume_path = '/'.join([run_folder, preempt.RESUME_FILE])
  resumed = None
  if getattr(opts, 'auto_resume', False) and os.path.exists(resume_path):
    template = {'seeds': {'eval_model_seed': eval_model_seed,
                          'train_data_seed': train_data_seed,
                          'train_model_seed': train_model_seed},
                'opt_state': opt_state,
                'model': model}
    resumed = preempt.load(resume_path, template)
    model = resumed['state']['model']
    opt_state = resumed['state']['opt_state']
    eval_model_seed = resumed['state']['seeds']['eval_model_seed']
    train_data_seed = resumed['state']['seeds']['train_data_seed']
    train_model_seed = resumed['state']['seeds']['train_model_seed']
    start_iter = resumed['iter']
    preempt.restore_log(log_path, resumed['log'])
    print("Resuming from", resume_path, "at iteration", start_iter, flush=True)

  ### Setup log.h5 ###

  eval_ind = np.searchsorted(opts.eval_sched, start_iter)
  ckpt_ind = np.searchsorted(opts.ckpt_sched, start_iter)

  train_metrics = {m: [] for m in ALL_TRAIN_METRICS}
  # We'll always want train iters
  train_metrics['iter'] = []

  results = h5.File('/'.join([run_folder, 'log.h5']), 'a')
  for m in train_metrics:
    if 'train_{}'.format(m) not in results:
      results.create_dataset('train_{}'.format(m), shape=(0,), maxshape=(None,), dtype=float)
  if 'eval_iter' not in results:
    results.create_dataset('eval_iter', shape=(0,), maxshape=(None,), dtype=int)
  results.close()

  ### MAIN TRAIN LOOP ###
  # Runs eval and checkpoints according to schedule
  # Note i = iterations = # sequences seen
  
  early_stop_history = []
  if resumed is not None:
    for m, v in resumed['train_metrics'].items():
      train_metrics[m] = list(v)
    early_stop_history = list(resumed['early_stop_history'])
  watcher = preempt.StopWatcher(opts.stop_file, opts.resume_every_sec) if getattr(opts, 'auto_resume', False) else None
  stopped_early = False
  steps_per_call = max(1, getattr(opts, 'steps_per_call', 1))
  multi_step = None
  if steps_per_call > 1:
    multi_step = make_multi_step(train_sample_fn, fwd_fn_to_use, optimizer, opts.train_microbs,
                                 opts.weight_decay, steps_per_call, getattr(opts, 'scan_unroll', 1))
  # With steps_per_call = K > 1, the checks below run every K steps, so an eval or checkpoint
  # happens at the first multiple of K steps at or after its scheduled iteration.
  i = start_iter
  while i < opts.train_iters:
    # Resume checkpoint, written before this iteration's eval, so log.h5 holds exactly the
    # evals before i and train_metrics the steps since the last eval.
    if watcher is not None:
      stop = watcher.stop_requested() or (opts.debug_stop_at_iter is not None and i >= opts.debug_stop_at_iter)
      if stop or (i > start_iter and watcher.save_due()):
        preempt.save(resume_path, i,
                     {'seeds': {'eval_model_seed': eval_model_seed,
                                'train_data_seed': train_data_seed,
                                'train_model_seed': train_model_seed},
                      'opt_state': opt_state,
                      'model': model},
                     train_metrics, early_stop_history, log_path)
        watcher.mark_saved()
        if stop:
          print("Stopped at iteration", i, "- resume file written:", resume_path, flush=True)
          return 'preempted'

    if eval_ind < len(opts.eval_sched) and i >= opts.eval_sched[eval_ind]:
      if not opts.suppress_output:
        print('-'*10 + str(i))
      eval_model_seed, current_eval_seed = jax.random.split(eval_model_seed, 2)
      out = evaluate(model=model,
                      fwd_fn=fwd_fn_to_use,
                      key=current_eval_seed,
                      eval_data=eval_data,
                      eval_batch_size=opts.eval_bs)
      if opts.use_wandb:
        for k in out:
          for m in out[k]:
            wandb.log({'-'.join([k, m]): jnp.mean(out[k][m]), 'iteration': i}, step=i//opts.train_bs)
      results = h5.File('/'.join([run_folder, 'log.h5']), 'a')
      accs = write_eval_to_log(results, out, opts, model, fwd_fn_to_use, eval_data, current_eval_seed)
      results['eval_iter'].resize(results['eval_iter'].shape[0]+1, axis=0)
      results['eval_iter'][-1] = i
      if opts.log_means_only:
        project_metrics.log_time_and_memory(results)
      if len(train_metrics['iter']) > 0:
        if not opts.suppress_output:
          print('-')
        if opts.use_wandb:
          wandb.log({**{m: train_metrics[m][-1] for m in ALL_TRAIN_METRICS}, 'iteration': i}, step=i//opts.train_bs)
        write_train_metrics_to_log(results, train_metrics, opts)
      results.close()
      eval_ind += 1
      if opts.early_stop_evaluator in accs:
        metric = getattr(opts, 'early_stop_metric', 'in_context_acc')
        early_stop_history.append((i, accs[opts.early_stop_evaluator][metric]))
        if should_early_stop(early_stop_history, opts):
          print("Early stopping at", i, "(ICL stayed below half-peak for", opts.early_stop_patience, "sequences)")
          stopped_early = True
          break

    if ckpt_ind < len(opts.ckpt_sched) and i >= opts.ckpt_sched[ckpt_ind]:
      if not opts.suppress_output:
        print("Checkpointing...", i)
      ckpt = {'iter': i,
              'seeds': {'eval_model_seed': eval_model_seed,
                        'train_data_seed': train_data_seed,
                        'train_model_seed': train_model_seed}, 
              'opt_state': opt_state,
              'model': model}
      num = '{}'.format(i).zfill(11)
      eqx.tree_serialise_leaves('/'.join([ckpt_folder, num+".eqx"]), ckpt)
      if len(train_metrics['iter']) > 0:
        if not opts.suppress_output:
          print(train_metrics['iter'][-1], train_metrics['loss'][-1])
      ckpt_ind += 1

    if multi_step is not None:
      metrics, model, opt_state, train_data_seed, train_model_seed = multi_step(
        model, opt_state, train_data_seed, train_model_seed, data)
      train_metrics['iter'].extend(range(i + opts.train_bs, i + (steps_per_call + 1) * opts.train_bs, opts.train_bs))
      for m in metrics:
        train_metrics[m].append(metrics[m])
      i += steps_per_call * opts.train_bs
      continue

    # Train step -- the train_data_seed is split and passed along (a la functional
    # programming)
    train_data_seed, current_data_seed = jax.random.split(train_data_seed)
    # batch is a dict with keys 'examples' and 'labels'
    # 'examples' is [batch_size, train_context_len + 1, embedding_dim]
    # 'labels' is [batch_size, train_context_len + 1]
    # (the +1 is for the target/query)
    batch = train_data_sampler(current_data_seed)

    train_model_seed, current_model_seed = jax.random.split(train_model_seed)
    metrics, model, opt_state = train_step(model=model, 
                                            fwd_fn=fwd_fn_to_use,
                                            optimizer=optimizer, 
                                            opt_state=opt_state, 
                                            microbs=opts.train_microbs, 
                                            weight_decay=opts.weight_decay,
                                            x=batch['examples'], 
                                            y=batch['labels'], 
                                            key=current_model_seed)
    train_metrics['iter'].append(i+opts.train_bs)
    for m in metrics:
      train_metrics[m].append(metrics[m])
    if opts.use_wandb:
      if i % 1000*opts.train_bs == 0:
        # Ideally we'd log learning rate, but hard to access with jax
        wandb.log({**metrics, 'iteration': i}, step=1+i//opts.train_bs)
    i += opts.train_bs

  if not stopped_early:
    i -= opts.train_bs  # as in the original for-loop: i = start of the last training step
  print("End of training")
  # When stopping early, the model was just evaluated at iteration i (before any further
  # training), so we skip the duplicate final evaluation.
  final_iter = i if stopped_early else i + opts.train_bs
  results = h5.File('/'.join([run_folder, 'log.h5']), 'a')
  if not stopped_early:
    eval_model_seed, current_eval_seed = jax.random.split(eval_model_seed, 2)
    out = evaluate(model=model,
                    fwd_fn=fwd_fn_to_use,
                    key=current_eval_seed,
                    eval_data=eval_data,
                    eval_batch_size=opts.eval_bs)
    if len(train_metrics['iter']) > 0:
      print('-')
      write_train_metrics_to_log(results, train_metrics, opts)
    write_eval_to_log(results, out, opts, model, fwd_fn_to_use, eval_data, current_eval_seed)
    results['eval_iter'].resize(results['eval_iter'].shape[0]+1, axis=0)
    results['eval_iter'][-1] = final_iter
  results.attrs['stopped_early'] = stopped_early
  results.attrs['final_iter'] = final_iter
  results.close()
  if os.path.exists(resume_path):
    os.remove(resume_path)  # the run is finished; the final checkpoint (if any) is below

  if opts.ckpt_sched[-1] <= opts.train_iters:
    print("Checkpointing...", i + opts.train_bs)
    ckpt = {'iter': i + opts.train_bs,
            'seeds': {'eval_model_seed': eval_model_seed,
                      'train_data_seed': train_data_seed,
                      'train_model_seed': train_model_seed}, 
            'opt_state': opt_state,
            'model': model}
    num = '{}'.format(i + opts.train_bs).zfill(11)
    eqx.tree_serialise_leaves('/'.join([ckpt_folder, num+".eqx"]), ckpt)


if __name__ == "__main__":
  parser = main_utils.create_parser()
  opto.add_args_to_parser(parser)
  opts = parser.parse_args()
  start = time()
  status = run_with_opts(opts)
  end = time()
  print("total training time (min): ", (end-start) / 60.)
  if status == 'preempted':
    # The resume file is written. Ignore further stop signals during interpreter shutdown, where
    # Python restores default handlers and a second SIGTERM (group signal + launcher) would kill us.
    import signal
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
      signal.signal(sig, signal.SIG_IGN)
    sys.exit(preempt.PREEMPTED_EXIT_CODE)