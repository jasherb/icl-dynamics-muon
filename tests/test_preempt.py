"""Preemption-safe resume (preempt.py + main.py --auto_resume)."""
import os
import pickle
import signal
import subprocess
import sys
import time

import h5py
import numpy as np
import pytest

from test_muon_opt import make_args, run_main

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDS = {
  'adam': ['--optimizer', 'adam'],
  'muon': ['--optimizer', 'muon_routed', '--muon_attn', '--muon_readout'],
}
COMMON = ['--log_means_only', '--log_mech']


def read_all(path):
  out = {}
  with h5py.File(path, 'r') as f:
    f.visititems(lambda n, o: out.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
    attrs = dict(f.attrs)
  return out, attrs


def assert_same_logs(a_path, b_path):
  a, a_attrs = read_all(a_path)
  b, b_attrs = read_all(b_path)
  assert sorted(a) == sorted(b)
  for k in a:
    if k.startswith('time/'):  # wall clock and memory differ between runs
      continue
    np.testing.assert_array_equal(a[k], b[k], err_msg=k)
  assert a_attrs == b_attrs


@pytest.mark.parametrize('cond', sorted(CONDS))
def test_preempt_then_resume_is_bitwise_identical(tmp_path, cond):
  extra = CONDS[cond] + COMMON
  run_main(tmp_path, 'ref', extra).close()

  # Stop mid eval-interval (evals at 0, 640, 1280, 1920, 2560), so pending train metrics matter.
  status = run_main(tmp_path, 'pre', extra + ['--auto_resume', '--debug_stop_at_iter', '1600'],
                    return_status=True)
  assert status == 'preempted'
  run_dir = tmp_path / 'runs' / 'pre'
  with open(run_dir / 'resume.pkl', 'rb') as f:
    meta = pickle.load(f)
  assert meta['iter'] == 1600
  assert len(meta['train_metrics']['loss']) == (1600 - 1280) // 32

  # Simulate a hard kill some time after the checkpoint: log.h5 has rows the checkpoint
  # does not know about. Resuming must discard them.
  with h5py.File(run_dir / 'log.h5', 'a') as f:
    names = []
    f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
    for n in names:
      f[n].resize(f[n].shape[0] + 1, axis=0)
    f.create_dataset('junk', data=np.zeros(3))

  status = run_main(tmp_path, 'pre', extra + ['--auto_resume'], return_status=True)
  assert status is None
  assert not os.path.exists(run_dir / 'resume.pkl')  # removed once the run finished
  assert_same_logs(tmp_path / 'runs' / 'ref' / 'log.h5', run_dir / 'log.h5')


def test_periodic_resume_saves_do_not_change_results(tmp_path):
  extra = CONDS['muon'] + COMMON
  run_main(tmp_path, 'ref', extra).close()
  # --resume_every_sec 0 writes a resume file before every step
  status = run_main(tmp_path, 'often', extra + ['--auto_resume', '--resume_every_sec', '0'],
                    return_status=True)
  assert status is None
  assert_same_logs(tmp_path / 'runs' / 'ref' / 'log.h5', tmp_path / 'runs' / 'often' / 'log.h5')


def _start(tmp_path, run, extra):
  args = make_args(tmp_path, run, extra)
  log = open(tmp_path / f'{run}.out', 'a')
  return subprocess.Popen([sys.executable, 'main.py'] + args, cwd=REPO, stdout=log,
                          stderr=subprocess.STDOUT)


def _wait_for(path, timeout):
  t0 = time.time()
  while not os.path.exists(path):
    assert time.time() - t0 < timeout, f'{path} did not appear'
    time.sleep(0.5)


def test_sigterm_and_stop_file_in_subprocess(tmp_path):
  stop = tmp_path / 'STOP'
  extra = CONDS['muon'] + COMMON + ['--auto_resume', '--stop_file', str(stop),
                                    '--train_iters', '3200000', '--eval_every', '64000']
  run_dir = tmp_path / 'runs' / 'sub'

  # 1. SIGTERM while training: resume file written, exit code 75. A second SIGTERM (as from a
  #    process-group signal plus the launcher forwarding it) must not skip the checkpoint.
  p = _start(tmp_path, 'sub', extra)
  _wait_for(run_dir / 'log.h5', 120)
  time.sleep(5)
  p.send_signal(signal.SIGTERM)
  p.send_signal(signal.SIGTERM)
  assert p.wait(timeout=120) == 75, open(tmp_path / 'sub.out').read()
  with open(run_dir / 'resume.pkl', 'rb') as f:
    it1 = pickle.load(f)['iter']
  assert it1 > 0

  # 2. Restart with the stop file present: loads the resume file, stops at the same iteration.
  stop.write_text('')
  p = _start(tmp_path, 'sub', extra)
  assert p.wait(timeout=120) == 75, open(tmp_path / 'sub.out').read()
  with open(run_dir / 'resume.pkl', 'rb') as f:
    assert pickle.load(f)['iter'] == it1
  out = open(tmp_path / 'sub.out').read()
  assert 'Resuming from' in out


# --steps_per_call K runs K steps per compiled call. With eval_every 640 = 20 steps x 32,
# K = 20 puts evals at exactly the same iterations as the per-step loop.
MULTI = ['--steps_per_call', '20']


@pytest.mark.parametrize('cond', sorted(CONDS))
def test_multi_step_matches_per_step_loop(tmp_path, cond):
  extra = CONDS[cond] + COMMON
  run_main(tmp_path, 'single', extra).close()
  run_main(tmp_path, 'multi', extra + MULTI).close()
  a, a_attrs = read_all(tmp_path / 'runs' / 'single' / 'log.h5')
  b, b_attrs = read_all(tmp_path / 'runs' / 'multi' / 'log.h5')
  assert sorted(a) == sorted(b) and a_attrs == b_attrs
  np.testing.assert_array_equal(a['eval_iter'], b['eval_iter'])
  differs = []
  for k in [k for k in a if not k.startswith('time/')]:
    # same computation, compiled as one scan: allow float32 rounding differences only
    np.testing.assert_allclose(a[k], b[k], rtol=1e-4, atol=1e-5, err_msg=k)
    if not np.array_equal(a[k], b[k]):
      differs.append(k)
  print(f'{cond}: {len(differs)} of {len(a)} datasets not bitwise equal', differs[:5])


def test_multi_step_preempt_resume_is_bitwise_identical(tmp_path):
  extra = CONDS['muon'] + COMMON + MULTI
  run_main(tmp_path, 'ref', extra).close()
  status = run_main(tmp_path, 'pre', extra + ['--auto_resume', '--debug_stop_at_iter', '1600'],
                    return_status=True)
  assert status == 'preempted'
  with open(tmp_path / 'runs' / 'pre' / 'resume.pkl', 'rb') as f:
    assert pickle.load(f)['iter'] == 1920  # the first chunk boundary at or after 1600
  assert run_main(tmp_path, 'pre', extra + ['--auto_resume'], return_status=True) is None
  assert_same_logs(tmp_path / 'runs' / 'ref' / 'log.h5', tmp_path / 'runs' / 'pre' / 'log.h5')


def test_resume_with_sparser_eval_schedule_keeps_training_identical(tmp_path):
  """sweep.py --dense_evals switches running jobs to a sparser late eval schedule when they
  resume. Evals have their own RNG keys, so the training trajectory must not change: weight
  statistics at the evals both runs share are bitwise equal."""
  extra = CONDS['muon'] + COMMON
  run_main(tmp_path, 'ref', extra).close()  # evals at 0, 640, 1280, 1920, 2560 (+ final)
  status = run_main(tmp_path, 'sp', extra + ['--auto_resume', '--debug_stop_at_iter', '1600'],
                    return_status=True)
  assert status == 'preempted'
  sched = str(tmp_path / 'sched.pkl')
  with open(sched, 'wb') as f:
    pickle.dump([0, 640, 1280, 2560], f)  # drops the eval at 1920
  args = extra + ['--auto_resume', '--eval_sched_file', sched]
  import test_muon_opt
  orig = test_muon_opt.make_args
  def make_args_sched(tmp_path_, run, extra_):
    a = orig(tmp_path_, run, extra_)
    i = a.index('--eval_every')
    return a[:i] + a[i + 2:]  # exactly one eval-schedule flag may be given
  test_muon_opt.make_args = make_args_sched
  try:
    status = run_main(tmp_path, 'sp', args, return_status=True)
  finally:
    test_muon_opt.make_args = orig
  assert status is None
  a, _ = read_all(tmp_path / 'runs' / 'ref' / 'log.h5')
  b, _ = read_all(tmp_path / 'runs' / 'sp' / 'log.h5')
  ref_iters, sp_iters = list(a['eval_iter']), list(b['eval_iter'])
  assert sp_iters == [x for x in ref_iters if x != 1920]
  rows_a = [ref_iters.index(x) for x in sp_iters]
  wkeys = [k for k in a if k.startswith('weights/')]
  assert wkeys
  for k in wkeys:
    np.testing.assert_array_equal(a[k][rows_a], b[k], err_msg=k)
