"""Launcher and experiment-definition tests for muon_icl/sweep.py (no JAX, no data needed).

The launcher test runs a fake main.py that records which GPU it was given and when it ran, so it
checks the real subprocess handling: one GPU per job via CUDA_VISIBLE_DEVICES, the per-GPU caps,
and the fill order.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'muon_icl'))
import sweep  # noqa: E402

FAKE_MAIN = '''
import json, os, sys, time
args = sys.argv[1:]
name = args[args.index('--run') + 1]
t0 = time.time()
time.sleep(float(os.environ['FAKE_SLEEP']))
with open(os.path.join(os.environ['FAKE_OUT'], name + '.json'), 'w') as f:
  json.dump({'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'start': t0, 'end': time.time()}, f)
'''


def sweep_args(tmp_path, **kw):
  d = dict(data_dir=str(tmp_path / 'data'), runs_dir=str(tmp_path / 'runs'), max_iters=64_000_000,
           early_stop_patience=8_000_000, ckpt_every=16_000_000, resume_every_sec=300,
           steps_per_call=125, scan_unroll=1, dense_evals=400, late_eval_every=100_000,
           tuned_lr=1e-4, tuned_lr_by_cond=None)
  d.update(kw)
  os.makedirs(d['runs_dir'], exist_ok=True)
  return argparse.Namespace(**d)


def launcher_args(tmp_path, gpus, jobs):
  return argparse.Namespace(runs_dir=str(tmp_path / 'runs'), jobs=jobs, control_file=None,
                            control_every=0.1, start_gap=0, max_retries=0, nice=0,
                            mem_fraction=None, compile_cache=None, python=sys.executable, gpus=gpus)


# ------------------------------------------------------------------------------ --gpus parsing

def test_parse_gpus():
  assert sweep.parse_gpus(None) is None
  assert sweep.parse_gpus('') is None
  assert sweep.parse_gpus('1:3,0:1') == [('1', 3), ('0', 1)]
  assert sweep.parse_gpus(' 0:2 ') == [('0', 2)]
  for bad in ['1', '1:', '1:0', '1:x', ':3', '1:3,1:1']:
    with pytest.raises(ValueError):
      sweep.parse_gpus(bad)


def test_pick_gpu_fills_in_order():
  gpus = [('1', 3), ('0', 1)]
  assert sweep.pick_gpu(gpus, {}) == '1'
  assert sweep.pick_gpu(gpus, {'1': 2}) == '1'
  assert sweep.pick_gpu(gpus, {'1': 3}) == '0'
  assert sweep.pick_gpu(gpus, {'1': 3, '0': 1}) is None
  assert sweep.pick_gpu(gpus, {'1': 1, '0': 1}) == '1'


# ------------------------------------------------------------------------------ E4lr

def test_e4lr_runs(tmp_path):
  a = sweep_args(tmp_path)
  runs = sweep.experiment_runs('E4lr', a)
  names = [n for n, _ in runs]
  assert names == [f'E4_{c}_lr3e-5_zipf1_s{s}' for s in range(3) for c in ['AA', 'AM']]
  for name, args in runs:
    cond = name.split('_')[1]
    assert args[args.index('--lr') + 1] == repr(3e-5)
    assert args[args.index('--zipf_alpha') + 1] == '1.0'
    assert args[args.index('--optimizer') + 1] == ('adam' if cond == 'AA' else 'muon_routed')
    assert ('--muon_readout' in args) == (cond == 'AM') and '--muon_attn' not in args
    assert '--eval_sched_file' in args and '--auto_resume' in args
  # Disjoint from the E4 runs at the tuned lr, which share the E4_ prefix.
  e4 = {n for exp in ['E4', 'E4x'] for n, _ in sweep.experiment_runs(exp, a)}
  assert not e4 & set(names)


def test_dry_run_prints_gpu_plan(tmp_path):
  cmd = [sys.executable, os.path.join(REPO, 'muon_icl', 'sweep.py'), 'E4lr',
         '--data_dir', str(tmp_path / 'data'), '--runs_dir', str(tmp_path / 'runs'),
         '--dense_evals', '400', '--gpus', '1:3,0:1', '--jobs', '4']
  out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
  assert 'E4lr: 6 runs, 0 already done, 6 to run' in out
  assert 'GPU 1: 3, GPU 0: 1 -> at most 4 jobs at once' in out
  bad = subprocess.run(cmd[:-4] + ['--gpus', '1:3,1:1'], capture_output=True, text=True)
  assert bad.returncode != 0 and 'duplicate GPU id' in bad.stderr


# ------------------------------------------------------------------------------ launcher

def run_fake_queue(tmp_path, monkeypatch, gpus, jobs, n_runs, sleep_s=1.5):
  repo = tmp_path / 'repo'
  out = tmp_path / 'out'
  repo.mkdir()
  out.mkdir()
  (repo / 'main.py').write_text(FAKE_MAIN)
  monkeypatch.setenv('FAKE_OUT', str(out))
  monkeypatch.setenv('FAKE_SLEEP', str(sleep_s))
  monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
  real_sleep = time.sleep
  monkeypatch.setattr(sweep.time, 'sleep', lambda s: real_sleep(min(s, 0.1)))
  os.makedirs(tmp_path / 'runs', exist_ok=True)
  todo = [(f'job{i}', ['--run', f'job{i}']) for i in range(n_runs)]
  launcher = sweep.Launcher(launcher_args(tmp_path, gpus, jobs), todo, str(repo))
  rc = launcher.run()
  recs = {p[:-5]: json.loads((out / p).read_text()) for p in os.listdir(out)}
  return rc, launcher, recs


def max_overlap(intervals):
  events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals],
                  key=lambda x: (x[0], x[1]))
  cur = best = 0
  for _, d in events:
    cur += d
    best = max(best, cur)
  return best


def test_launcher_pins_jobs_to_gpus(tmp_path, monkeypatch):
  rc, launcher, recs = run_fake_queue(tmp_path, monkeypatch, gpus='1:2,0:1', jobs=8, n_runs=6)
  assert rc == 0 and sorted(launcher.done) == sorted(f'job{i}' for i in range(6))
  assert set(recs) == {f'job{i}' for i in range(6)}
  by_gpu = {}
  for r in recs.values():
    by_gpu.setdefault(r['gpu'], []).append((r['start'], r['end']))
  assert set(by_gpu) <= {'1', '0'}
  assert max_overlap(by_gpu.get('1', [])) <= 2
  assert max_overlap(by_gpu.get('0', [])) <= 1
  assert max_overlap([iv for ivs in by_gpu.values() for iv in ivs]) <= 3  # sum of the caps, below --jobs
  first = min(recs.values(), key=lambda r: r['start'])
  assert first['gpu'] == '1'  # GPU 1 is listed first, so it fills first
  assert max_overlap([iv for ivs in by_gpu.values() for iv in ivs]) == 3  # all three slots were used
  status = json.loads((tmp_path / 'runs' / '_launcher_status.json').read_text())
  assert status['gpus'] == '1:2,0:1' and status['running'] == []


FAKE_MAIN_PAUSABLE = '''
import json, os, signal, sys, time
args = sys.argv[1:]
name = args[args.index('--run') + 1]
gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
def record(event):
  with open(os.path.join(os.environ['FAKE_OUT'], name + '.jsonl'), 'a') as f:
    f.write(json.dumps({'event': event, 'gpu': gpu, 't': time.time()}) + '\\n')
def on_term(*_):
  record('paused')
  sys.exit(75)  # what main.py does after writing its resume file
signal.signal(signal.SIGTERM, on_term)
record('start')
time.sleep(float(os.environ['FAKE_SLEEP']))
record('done')
'''


def test_lower_limit_empties_the_last_listed_gpu(tmp_path, monkeypatch):
  """With --gpus 1:2,0:1, lowering the control file from 3 to 2 pauses the job on GPU 0 (listed last),
  not the newest job, and nothing starts on GPU 0 again while the limit is 2."""
  import threading
  repo, out = tmp_path / 'repo', tmp_path / 'out'
  repo.mkdir()
  out.mkdir()
  (repo / 'main.py').write_text(FAKE_MAIN_PAUSABLE)
  control = tmp_path / 'NNDL_MAX_JOBS'
  control.write_text('3')
  monkeypatch.setenv('FAKE_OUT', str(out))
  monkeypatch.setenv('FAKE_SLEEP', '2.5')
  monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
  real_sleep = time.sleep
  monkeypatch.setattr(sweep.time, 'sleep', lambda s: real_sleep(min(s, 0.1)))
  os.makedirs(tmp_path / 'runs', exist_ok=True)
  a = launcher_args(tmp_path, gpus='1:2,0:1', jobs=8)
  a.control_file = str(control)
  todo = [(f'job{i}', ['--run', f'job{i}']) for i in range(4)]
  launcher = sweep.Launcher(a, todo, str(repo))
  timer = threading.Timer(1.2, lambda: control.write_text('2'))
  timer.start()
  try:
    rc = launcher.run()
  finally:
    timer.cancel()
  ev = {p[:-6]: [json.loads(l) for l in (out / p).read_text().splitlines()] for p in os.listdir(out)}
  assert rc == 0 and sorted(launcher.done) == [f'job{i}' for i in range(4)] and launcher.preemptions == 1
  paused = [(n, e) for n, es in ev.items() for e in es if e['event'] == 'paused']
  assert len(paused) == 1 and paused[0][1]['gpu'] == '0'  # the GPU-0 job, though another job was newer
  t_drop = paused[0][1]['t']
  assert all(e['gpu'] == '1' for es in ev.values() for e in es if e['event'] == 'start' and e['t'] > t_drop)
  assert all(es[-1]['event'] == 'done' for es in ev.values())


def test_launcher_without_gpus_leaves_env_alone(tmp_path, monkeypatch):
  rc, launcher, recs = run_fake_queue(tmp_path, monkeypatch, gpus=None, jobs=2, n_runs=3, sleep_s=0.5)
  assert rc == 0 and len(recs) == 3
  assert all(r['gpu'] is None for r in recs.values())
  assert max_overlap([(r['start'], r['end']) for r in recs.values()]) <= 2
