"""Generate and run the Muon x ICL experiments (see muon_icl/README.md).

Every run is one call of main.py. The base configuration is the main 2-layer run of
coopetition_paper_sweep.py (Singh et al. 2025), plus our project flags.

Usage (from the repo root):
  # 0. one-off: build the evaluator data (needs omniglot_features_norotate.h5)
  python muon_icl/sweep.py eval --data_dir DATA --runs_dir RUNS --run

  # 1. list what an experiment would run (no --run = dry run)
  python muon_icl/sweep.py pilot --data_dir DATA --runs_dir RUNS

  # 2. run it, N processes at a time (finished runs are skipped, unfinished ones resume)
  python muon_icl/sweep.py pilot --data_dir DATA --runs_dir RUNS --run --jobs 6

  # 3. shared GPU: several experiments in priority order, job count set by a control file
  python muon_icl/sweep.py smoke E0 pilot E1 --data_dir DATA --runs_dir RUNS --run \
      --control_file /path/NNDL_MAX_JOBS --jobs 6 --mem_fraction 0.08

  # 4. several GPUs: --gpus ID:MAXJOBS,... gives each job one GPU (CUDA_VISIBLE_DEVICES), filling
  #    the GPUs in the order listed, e.g. GPU 1 up to 3 jobs, then GPU 0 up to 1:
  python muon_icl/sweep.py E4lr ... --run --gpus 1:3,0:1 --jobs 4

Control file (--control_file): holds the maximum number of jobs allowed right now. It is read
every 10 s; missing, unreadable or non-integer means 0. If more jobs run than allowed, the
newest get SIGTERM: they write a resume file and exit with code 75, and go back to the front
of the queue. New jobs start only while fewer run than allowed (and fewer than --jobs).
SIGTERM/SIGINT to the launcher (or its process group) stops all jobs the same way, then exits.
Status: RUNS/_launcher_status.json, rewritten every few seconds.

Experiments:
  eval    build runs/default_eval/eval_data.h5 (as in the paper)
  smoke   4 conditions, 0.5M sequences, 1 seed: checks everything runs on the target machine
  E0      reproduction: AA, lr 1e-5, seeds 0-2
  pilot   4 conditions x 4 learning rates x seed 0
  pilot_hi  4 conditions x lr 3e-4 x seed 0 (checks that the lr grid brackets the best lr)
  E1      4 conditions x 4 learning rates x seeds 0-2
  E1x     4 conditions x seeds 3-4 at --tuned_lr (per-condition values can be given)
  E1hi    4 conditions x lr 3e-4 x seeds 1-2 (with pilot_hi: 3 seeds at lr 3e-4)
  E3      {AA, MM} x L2 strengths x seeds 0-2 at --tuned_lr
  E4      {AA, MM} x Zipf alpha 1.0 x seeds 0-2 at --tuned_lr
  E4x     {AM, MA} x Zipf alpha 1.0 x seeds 0-2 at --tuned_lr (completes the 2x2 under Zipf)
  E4lr    {AA, AM} x Zipf alpha 1.0 x lr 3e-5 x seeds 0-2 (does the E4 result depend on the lr?)
  E5      SGD (no momentum, as in the repo) x 3 learning rates x seeds 0-2 (optional)
"""
import argparse
import json
import os
import pickle
import signal
import shlex
import subprocess
import sys
import time

import h5py

CONDITIONS = {
  # name: (optimizer flags)
  'AA': ['--optimizer', 'adam'],
  'AM': ['--optimizer', 'muon_routed', '--muon_readout'],
  'MA': ['--optimizer', 'muon_routed', '--muon_attn'],
  'MM': ['--optimizer', 'muon_routed', '--muon_attn', '--muon_readout'],
}
LRS = [3e-6, 1e-5, 3e-5, 1e-4]
L2S = [1e-5, 1e-4]
E4LR_LRS = [3e-5]  # E4lr: one step below the lr tuned on uniform classes (1e-4)


def seed_flags(seed):
  # init/train/eval seeds must all differ (main_utils.check_opts); eval seed stays 1.
  return ['--init_seed', str(5 + 100 * seed), '--train_seed', str(2 + 100 * seed)]


def eval_every_for(lr):
  """Evaluate more often when dynamics are faster (higher lr). 100k at lr=1e-5 (paper)."""
  return int(min(200_000, max(25_000, round(1e5 * 1e-5 / lr, -3))))


def eval_args(a, lr):
  """Eval flags. With --dense_evals N > 0: the usual spacing (eval_every_for) for the first N evals,
  then every max(spacing, --late_eval_every). Evals use their own RNG keys, so training is the same
  for any schedule; this only saves eval time late in long runs, where curves change slowly.
  At lr <= 1e-5 the schedule is identical to plain --eval_every."""
  every = eval_every_for(lr)
  if a.dense_evals <= 0:
    return ['--eval_every', str(every)]
  t_dense = a.dense_evals * every
  late = max(every, a.late_eval_every)
  sched = list(range(0, min(t_dense, a.max_iters), every)) + list(range(t_dense, a.max_iters, late))
  d = os.path.join(a.runs_dir, '_eval_sched')
  os.makedirs(d, exist_ok=True)
  path = os.path.join(d, f'every{every}_dense{a.dense_evals}_late{late}_max{a.max_iters}.pkl')
  if not os.path.exists(path):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
      pickle.dump(sched, f)
    os.replace(tmp, path)
  return ['--eval_sched_file', path]


def base_args(data_dir, runs_dir, max_iters):
  return [
    '--raw_name', '--base_folder', runs_dir, '--suppress_output',
    '--data_type', 'file', '--data_file', os.path.join(data_dir, 'omniglot_features_reordered.h5'),
    '--pos_embedding_type', 'ape', '--depth', '2', '--d_model', '64', '--num_heads', '8',
    '--mixing_coeffs', '1.0', '--pt_burstiness', '1', '--train_context_len', '2', '--fs_relabel', '0',
    '--class_split', '12800', '0', '184', '--exemplar_split', '20', '0', '0',
    '--train_iters', str(max_iters),
    '--load_eval_data', os.path.join(runs_dir, 'default_eval', 'eval_data.h5'),
    '--log_means_only', '--log_mech',
  ]


def eval_data_args(data_dir, runs_dir):
  # Copied from coopetition_paper_sweep.py ("default_eval").
  return [
    '--raw_name', '--base_folder', runs_dir, '--run', 'default_eval', '--suppress_output',
    '--data_type', 'file', '--data_file', os.path.join(data_dir, 'omniglot_features_norotate.h5'),
    '--pos_embedding_type', 'ape', '--depth', '2', '--d_model', '64', '--num_heads', '8',
    '--init_seed', '5', '--train_seed', '2',
    '--mixing_coeffs', '1.0', '--pt_burstiness', '1', '--train_context_len', '2', '--fs_relabel', '0',
    '--class_split', '1600', '0', '23', '--exemplar_split', '5', '0', '15',
    '--train_iters', '101', '--eval_every', '50', '--eval_iters', '5000',
    '--lr', '0.00001', '--optimizer', 'adam',
    '--pe_names', 'train_eval', 'iwl_copy_avail', 'flip_icl', 'icl', 'pure_iwl',
    '--pe_classes', 'train', 'train', 'train', 'train', 'train',
    '--pe_exemplars', 'train', 'train', 'train', 'train', 'train',
    '--pe_burstiness', '1', '0', '1', '1', '0',
    '--pe_fs_relabel_scheme', 'None', 'None', 'flip', '01', 'None',
    '--pe_no_support', '0', '1', '0', '0', '1',
    '--pe_unique_rest', '0', '1', '0', '0', '1',
    '--pe_assign_query_label_random', '0', '1', '0', '0', '0',
    '--save_eval_data', 'eval_data.h5',
  ]


def make_run(name, cond, lr, seed, a, extra=()):
  args = base_args(a.data_dir, a.runs_dir, a.max_iters) + CONDITIONS[cond] + seed_flags(seed) + [
    '--run', name, '--lr', repr(lr),
  ]
  # an explicit --eval_every in extra (bench) overrides the schedule
  args += ['--eval_every', str(eval_every_for(lr))] if '--eval_every' in extra else eval_args(a, lr)
  if a.early_stop_patience > 0:
    args += ['--early_stop_patience', str(a.early_stop_patience)]
  if a.ckpt_every > 0:
    args += ['--ckpt_every', str(a.ckpt_every)]
  if a.steps_per_call > 1:
    args += ['--steps_per_call', str(a.steps_per_call), '--scan_unroll', str(a.scan_unroll)]
  # preemption-safe: resume file every --resume_every_sec, checkpoint + exit 75 on SIGTERM
  args += ['--auto_resume', '--resume_every_sec', str(a.resume_every_sec)]
  return name, args + list(extra)


def lr_tag(lr):
  return '{:.0e}'.format(lr).replace('e-0', 'e-')


def tuned_lr(a, cond):
  if a.tuned_lr_by_cond:
    d = dict(kv.split('=') for kv in a.tuned_lr_by_cond.split(','))
    return float(d[cond])
  assert a.tuned_lr is not None, 'this experiment needs --tuned_lr (or --tuned_lr_by_cond AA=..,MM=..)'
  return a.tuned_lr


def experiment_runs(exp, a):
  runs = []
  if exp == 'eval':
    return [('default_eval', eval_data_args(a.data_dir, a.runs_dir))]
  if exp == 'smoke':
    old = a.max_iters
    a.max_iters = 500_000
    for c in CONDITIONS:
      runs.append(make_run(f'smoke_{c}', c, 1e-4, 0, a))
    a.max_iters = old
  elif exp == 'cpu_pilot':
    # Cheap pilot for a laptop CPU: high lr (fast dynamics), coarser evals, no checkpoints.
    for c in CONDITIONS:
      name, args = make_run(f'cpu_{c}_lr1e-4_s0', c, 1e-4, 0, a)
      args[args.index('--eval_every') + 1] = '50000'
      runs.append((name, args))
  elif exp == 'bench':  # throughput of the fused loop: 0.4M sequences, AA and MM, two unroll factors
    old = a.max_iters
    a.max_iters = 400_000
    for c in ['AA', 'MM']:
      for k, u in [(125, 1), (125, 5)]:
        runs.append(make_run(f'bench_{c}_k{k}_u{u}', c, 1e-4, 0, a,
                             ['--eval_every', '50000', '--steps_per_call', str(k), '--scan_unroll', str(u)]))
    a.max_iters = old
  elif exp == 'E0':
    # Same names as the corresponding E1 runs, so E1 reuses them.
    for s in range(3):
      runs.append(make_run(f'E1_AA_lr1e-5_s{s}', 'AA', 1e-5, s, a))
  elif exp == 'pilot':
    # Highest lr first: fast runs give a full 2x2 comparison at one lr soonest.
    for lr in sorted(LRS, reverse=True):
      for c in CONDITIONS:
        runs.append(make_run(f'E1_{c}_lr{lr_tag(lr)}_s0', c, lr, 0, a))
  elif exp == 'pilot_hi':
    # The pilot's best lr (lowest loss at 20M) was 1e-4, the top of the grid, for every condition.
    # One step above it checks that the grid brackets the optimum.
    for c in CONDITIONS:
      runs.append(make_run(f'E1_{c}_lr3e-4_s0', c, 3e-4, 0, a))
  elif exp == 'E1hi':
    # Seeds 1-2 at lr 3e-4, so the top of the lr grid has 3 seeds like 1e-5 and 3e-5.
    for s in [1, 2]:
      for c in CONDITIONS:
        runs.append(make_run(f'E1_{c}_lr3e-4_s{s}', c, 3e-4, s, a))
  elif exp == 'E1':
    for s in range(3):
      for lr in sorted(LRS, reverse=True):
        for c in CONDITIONS:
          runs.append(make_run(f'E1_{c}_lr{lr_tag(lr)}_s{s}', c, lr, s, a))
  elif exp == 'E1x':
    for s in [3, 4]:
      for c in CONDITIONS:
        lr = tuned_lr(a, c)
        runs.append(make_run(f'E1_{c}_lr{lr_tag(lr)}_s{s}', c, lr, s, a))
  elif exp == 'E3':
    for s in range(3):
      for c in ['AA', 'MM']:
        lr = tuned_lr(a, c)
        for wd in L2S:
          runs.append(make_run(f'E3_{c}_lr{lr_tag(lr)}_l2{lr_tag(wd)}_s{s}', c, lr, s, a,
                               ['--weight_decay', repr(wd)]))
  elif exp == 'E4':
    for s in range(3):
      for c in ['AA', 'MM']:
        lr = tuned_lr(a, c)
        runs.append(make_run(f'E4_{c}_lr{lr_tag(lr)}_zipf1_s{s}', c, lr, s, a, ['--zipf_alpha', '1.0']))
  elif exp == 'E4x':
    # The two mixed conditions under Zipf, to see which parameter group carries the Zipf effect.
    # Same names and settings as E4, so analyze.py --prefix E4_ shows all four conditions.
    for s in range(3):
      for c in ['AM', 'MA']:
        lr = tuned_lr(a, c)
        runs.append(make_run(f'E4_{c}_lr{lr_tag(lr)}_zipf1_s{s}', c, lr, s, a, ['--zipf_alpha', '1.0']))
  elif exp == 'E4lr':
    # E4 ran at the lr tuned on uniform classes (1e-4). Under Zipf, Adam-readout runs (AA, MA) showed
    # a loss rise and a W_U rank collapse that Muon-readout runs did not. Check that this is not just
    # this lr being too high for Adam under skew: AA (collapse) vs AM (no collapse) one lr step lower.
    # Same naming as E4 (the lr is in the name), so analyze.py --prefix E4_ shows them by lr.
    for lr in E4LR_LRS:
      for s in range(3):
        for c in ['AA', 'AM']:
          runs.append(make_run(f'E4_{c}_lr{lr_tag(lr)}_zipf1_s{s}', c, lr, s, a, ['--zipf_alpha', '1.0']))
  elif exp == 'E5':
    for s in range(3):
      for lr in [1e-3, 1e-2, 1e-1]:
        name, args = make_run(f'E5_SGD_lr{lr_tag(lr)}_s{s}', 'AA', lr, s, a)
        args[args.index('adam')] = 'sgd'
        runs.append((name, args))
  else:
    raise ValueError(exp)
  return runs


def is_done(runs_dir, name):
  if name == 'default_eval':
    return os.path.exists(os.path.join(runs_dir, 'default_eval', 'eval_data.h5'))
  path = os.path.join(runs_dir, name, 'log.h5')
  if not os.path.exists(path):
    return False
  try:
    with h5py.File(path, 'r') as f:
      return 'final_iter' in f.attrs
  except OSError:
    return False


PREEMPTED = 75  # main.py exit code after writing its resume file (preempt.py)
KILL_AFTER_SEC = 240  # SIGKILL a job that has not exited this long after SIGTERM


def read_limit(control_file, cap):
  """Allowed number of jobs now: the control file's integer (0 if missing/invalid), at most cap."""
  if control_file is None:
    return cap
  try:
    with open(control_file) as f:
      return max(0, min(cap, int(f.read().strip())))
  except (OSError, ValueError):
    return 0


def parse_gpus(spec):
  """'1:3,0:1' -> [('1', 3), ('0', 1)]: GPU id and max jobs on it, in fill order. Empty -> None."""
  if not spec:
    return None
  out = []
  for part in spec.split(','):
    gid, _, cap = part.strip().partition(':')
    if not gid or not cap.isdigit() or int(cap) < 1:
      raise ValueError(f'bad --gpus entry {part!r}: expected ID:MAXJOBS, e.g. 1:3,0:1')
    out.append((gid, int(cap)))
  if len({g for g, _ in out}) != len(out):
    raise ValueError(f'duplicate GPU id in --gpus {spec!r}')
  return out


def pick_gpu(gpus, used):
  """First GPU (in --gpus order) with a free slot, or None. used: {gpu id: jobs on it now}."""
  for gid, cap in gpus:
    if used.get(gid, 0) < cap:
      return gid
  return None


def write_json_atomic(path, obj):
  tmp = path + '.tmp'
  with open(tmp, 'w') as f:
    json.dump(obj, f, indent=1)
  os.replace(tmp, path)


class Launcher:
  """Runs a queue of main.py jobs, keeping the number of running jobs at the allowed limit."""

  def __init__(self, a, todo, repo):
    self.a, self.repo = a, repo
    self.queue = list(todo)  # [(name, args)], highest priority first
    self.running = {}  # name -> dict(proc, args, started, term_at)
    self.done, self.failed, self.preemptions = [], [], 0
    self.retries = {}  # name -> times restarted after being killed from outside (e.g. OOM)
    self.last_launch = 0.0
    self.stop = False
    self.limit = 0
    self.last_read = 0.0
    self.gpus = parse_gpus(a.gpus)  # None: every job sees the GPUs the launcher sees
    self.env = dict(os.environ)
    self.env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'  # let several runs share one GPU
    if a.compile_cache:
      self.env['JAX_COMPILATION_CACHE_DIR'] = a.compile_cache
    if a.mem_fraction is not None:
      self.env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(a.mem_fraction)
    self.logs = os.path.join(a.runs_dir, '_stdout')
    os.makedirs(self.logs, exist_ok=True)
    self.status_path = os.path.join(a.runs_dir, '_launcher_status.json')
    self.started = time.time()

  def log(self, msg):
    print(f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}', flush=True)

  def on_signal(self, signum, frame):
    if not self.stop:
      self.log(f'launcher got signal {signum}: stopping all jobs (they checkpoint first)')
    self.stop = True

  def gpu_use(self):
    used = {}
    for r in self.running.values():  # jobs that were sent SIGTERM still hold their GPU until they exit
      if r['gpu'] is not None:
        used[r['gpu']] = used.get(r['gpu'], 0) + 1
    return used

  def launch(self, name, args, gpu=None):
    nice = self.a.nice
    env = self.env if gpu is None else dict(self.env, CUDA_VISIBLE_DEVICES=gpu)
    out = open(os.path.join(self.logs, name + '.log'), 'a')
    out.write(f'\n===== launch {time.strftime("%Y-%m-%d %H:%M:%S")}'
              f'{"" if gpu is None else f" on GPU {gpu}"} =====\n')
    out.flush()
    proc = subprocess.Popen([self.a.python, 'main.py'] + args, cwd=self.repo, stdout=out,
                            stderr=subprocess.STDOUT, env=env,
                            preexec_fn=(lambda: os.nice(nice)) if nice else None)
    out.close()
    self.running[name] = {'proc': proc, 'args': args, 'started': time.time(), 'term_at': None, 'gpu': gpu}
    self.last_launch = time.time()
    self.log(f'start {name} (pid {proc.pid}{"" if gpu is None else f", GPU {gpu}"})')

  def reap(self):
    for name in list(self.running):
      r = self.running[name]
      rc = r['proc'].poll()
      if rc is None:
        if r['term_at'] is not None and time.time() - r['term_at'] > KILL_AFTER_SEC:
          self.log(f'{name} ignored SIGTERM for {KILL_AFTER_SEC}s: SIGKILL (resumes from its last periodic resume file)')
          r['proc'].kill()
        continue
      del self.running[name]
      mins = (time.time() - r['started']) / 60
      if rc == 0:
        self.done.append(name)
        self.log(f'done {name} after {mins:.1f} min')
      elif rc == PREEMPTED or r['term_at'] is not None:
        self.preemptions += 1
        self.queue.insert(0, (name, r['args']))  # resume first when allowed again
        self.log(f'paused {name} after {mins:.1f} min (exit {rc}); back in queue')
      elif rc < 0 and self.retries.get(name, 0) < self.a.max_retries:
        # killed by a signal we did not send (e.g. the OOM killer): retry later, from its resume file
        self.retries[name] = self.retries.get(name, 0) + 1
        self.queue.append((name, r['args']))
        self.log(f'{name} killed by signal {-rc} after {mins:.1f} min; retry {self.retries[name]} queued')
      else:
        self.failed.append((name, rc))
        self.log(f'FAILED {name} exit {rc} after {mins:.1f} min; see _stdout/{name}.log')

  def scale(self):
    if time.time() - self.last_read >= self.a.control_every:
      new = read_limit(self.a.control_file, self.a.jobs)
      if self.gpus:
        new = min(new, sum(cap for _, cap in self.gpus))
      if new != self.limit:
        self.log(f'allowed jobs: {self.limit} -> {new}')
      self.limit, self.last_read = new, time.time()
    limit = 0 if self.stop else self.limit
    # Pause order when over the limit: with --gpus, jobs on the GPU listed last go first (so a
    # lower limit empties that GPU, e.g. the hot GPU 0 for 1:3,0:1); otherwise, and within a GPU,
    # the newest job goes first.
    rank = {g: i for i, (g, _) in enumerate(self.gpus or [])}
    active = sorted([n for n, r in self.running.items() if r['term_at'] is None],
                    key=lambda n: (rank.get(self.running[n]['gpu'], 0), self.running[n]['started']))
    for name in active[limit:][::-1]:  # last-listed GPU first, then newest first
      self.log(f'SIGTERM {name} (allowed {limit}, running {len(active)})')
      self.running[name]['term_at'] = time.time()
      self.running[name]['proc'].send_signal(signal.SIGTERM)
    # Start at most one job per --start_gap seconds: a starting job compiles with a host-memory
    # peak (~6 GB vs ~3 GB steady), and simultaneous starts got one job OOM-killed.
    if (not self.stop and self.queue and len(self.running) < limit
        and time.time() - self.last_launch >= self.a.start_gap):
      gpu = pick_gpu(self.gpus, self.gpu_use()) if self.gpus else None
      if self.gpus is None or gpu is not None:
        name, args = self.queue.pop(0)
        self.launch(name, args, gpu)

  def status(self):
    def resume_age(name):
      p = os.path.join(self.a.runs_dir, name, 'resume.pkl')
      return round(time.time() - os.path.getmtime(p)) if os.path.exists(p) else None
    write_json_atomic(self.status_path, {
      'time': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
      'launcher_pid': os.getpid(), 'pgid': os.getpgrp(),
      'control_file': self.a.control_file, 'allowed_jobs': self.limit, 'stopping': self.stop,
      'gpus': self.a.gpus,
      'running': [{'name': n, 'pid': r['proc'].pid, 'gpu': r['gpu'],
                   'running_min': round((time.time() - r['started']) / 60, 1),
                   'sigterm_sent': r['term_at'] is not None,
                   'last_resume_file_age_sec': resume_age(n)} for n, r in self.running.items()],
      'queued': [n for n, _ in self.queue],
      'done': self.done, 'failed': self.failed, 'preemptions': self.preemptions,
      'retries': self.retries,
    })

  def run(self):
    signal.signal(signal.SIGTERM, self.on_signal)
    signal.signal(signal.SIGINT, self.on_signal)
    self.log(f'launcher pid {os.getpid()}, pgid {os.getpgrp()}, {len(self.queue)} runs queued')
    while True:
      self.reap()
      if (self.stop and not self.running) or (not self.queue and not self.running):
        break
      self.scale()
      self.status()
      time.sleep(2)
    self.status()
    self.log(f'launcher exit: {len(self.done)} done, {len(self.failed)} failed, '
             f'{len(self.queue)} not finished, {self.preemptions} preemptions')
    return 1 if self.failed else 0


def main():
  p = argparse.ArgumentParser()
  p.add_argument('experiments', nargs='+', help='One or more experiments, run in this priority order.')
  p.add_argument('--data_dir', default=os.path.expanduser('~/nndl-icl-work/data/embeddings'))
  p.add_argument('--runs_dir', default=os.path.expanduser('~/nndl-icl-work/runs'))
  p.add_argument('--max_iters', type=int, default=64_000_000, help='Cap on sequences per run.')
  p.add_argument('--early_stop_patience', type=int, default=8_000_000, help='0 disables early stopping.')
  p.add_argument('--ckpt_every', type=int, default=16_000_000, help='0 disables checkpoints.')
  p.add_argument('--resume_every_sec', type=float, default=300, help='Resume-file interval per job.')
  p.add_argument('--steps_per_call', type=int, default=1, help='Training steps per compiled call (main.py).')
  p.add_argument('--scan_unroll', type=int, default=1)
  p.add_argument('--compile_cache', default=None, help='JAX persistent compilation cache directory.')
  p.add_argument('--tuned_lr', type=float, default=None)
  p.add_argument('--tuned_lr_by_cond', default=None, help='e.g. AA=1e-5,AM=1e-5,MA=3e-5,MM=3e-5')
  p.add_argument('--dense_evals', type=int, default=0,
                 help='If > 0: usual eval spacing for this many evals, then every --late_eval_every.')
  p.add_argument('--late_eval_every', type=int, default=100_000)
  p.add_argument('--defer_lr', type=float, nargs='*', default=[],
                 help='Runs with these learning rates go to the end of the queue, in the order listed '
                      '(e.g. 3e-5 1e-5 3e-6: all 3e-5 runs, then 1e-5, then 3e-6).')
  p.add_argument('--skip_lr', type=float, nargs='*', default=[],
                 help='Leave runs with these learning rates out of the queue (their files are kept).')
  p.add_argument('--run', action='store_true', help='Actually run (default: dry run).')
  p.add_argument('--jobs', type=int, default=4, help='Maximum concurrent jobs.')
  p.add_argument('--control_file', default=None,
                 help='File holding the number of jobs allowed now (read every --control_every s; '
                      'missing/invalid = 0). Without it, --jobs jobs run.')
  p.add_argument('--control_every', type=float, default=10)
  p.add_argument('--start_gap', type=float, default=45, help='Minimum seconds between job starts.')
  p.add_argument('--max_retries', type=int, default=2, help='Restarts of a job killed by a signal we did not send.')
  p.add_argument('--nice', type=int, default=19, help='Niceness of the jobs (0 = unchanged).')
  p.add_argument('--mem_fraction', type=float, default=None, help='XLA_PYTHON_CLIENT_MEM_FRACTION per job.')
  p.add_argument('--gpus', default=None,
                 help='ID:MAXJOBS,... e.g. 1:3,0:1: give each job one GPU via CUDA_VISIBLE_DEVICES, filling '
                      'GPUs in the order listed; total jobs also capped by --jobs and the control file.')
  p.add_argument('--python', default=sys.executable)
  a = p.parse_args()
  gpus = parse_gpus(a.gpus)  # fail fast on a malformed --gpus, also in a dry run
  a.data_dir = os.path.abspath(os.path.expanduser(a.data_dir))
  a.runs_dir = os.path.abspath(os.path.expanduser(a.runs_dir))
  os.makedirs(a.runs_dir, exist_ok=True)

  def run_lr(args):
    return float(args[args.index('--lr') + 1])
  def lr_in(args, lrs):
    return any(abs(run_lr(args) - d) <= 1e-3 * d for d in lrs)

  runs, seen = [], set()
  for exp in a.experiments:
    for n, args in experiment_runs(exp, a):
      if n not in seen and not lr_in(args, a.skip_lr):  # E0 and pilot are subsets of E1
        seen.add(n)
        runs.append((n, args))
  todo = [(n, args) for n, args in runs if not is_done(a.runs_dir, n)]
  # Queue order: non-deferred runs, then each --defer_lr group in the order listed; within each group,
  # paused runs (resume file exists) first, since their compute is already spent; otherwise the
  # experiment order above (stable sort).
  def resumable(n):
    return os.path.exists(os.path.join(a.runs_dir, n, 'resume.pkl'))
  def defer_rank(args):
    lr = run_lr(args)
    return next((i + 1 for i, d in enumerate(a.defer_lr) if abs(lr - d) <= 1e-3 * d), 0)
  todo.sort(key=lambda r: (defer_rank(r[1]), not resumable(r[0])))
  print(f'{" ".join(a.experiments)}: {len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to run')
  for n, args in todo:
    print('  ', n, '(resumes)' if resumable(n) else '')
  if gpus:
    print('GPU slots (fill order):', ', '.join(f'GPU {g}: {c}' for g, c in gpus),
          f'-> at most {min(a.jobs, sum(c for _, c in gpus))} jobs at once')
  if not a.run:
    if todo:
      print('\nexample command:\n', shlex.join([a.python, 'main.py'] + todo[0][1]))
    return
  repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  sys.exit(Launcher(a, todo, repo).run())


if __name__ == '__main__':
  main()
