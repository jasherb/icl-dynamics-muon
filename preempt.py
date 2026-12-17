"""Preemption-safe resume for main.py (project addition).

With --auto_resume, main.py keeps one resume file per run (run_folder/resume.pkl). It holds:
  - the model, optimizer state and RNG keys (so training continues deterministically),
  - what main.py keeps in memory between evals (pending train metrics, early-stop history),
  - a byte copy of log.h5 at that moment.
Resuming puts log.h5 back to that copy, so a preempted-then-resumed run writes the same log
as an uninterrupted one. The file is written atomically (temp file + rename).

A run is asked to stop by SIGTERM / SIGINT / SIGUSR1 or by the existence of --stop_file.
It then writes the resume file at the next training step and exits with PREEMPTED_EXIT_CODE.
Repeated signals are ignored (a SIGTERM sent to the whole process group can reach a job twice,
directly and forwarded by the launcher); use SIGKILL to stop without a checkpoint.
"""
import io
import os
import pickle
import signal
import time

import numpy as np
import jax
import equinox as eqx

PREEMPTED_EXIT_CODE = 75  # EX_TEMPFAIL: "try again later"
RESUME_FILE = 'resume.pkl'

_signals_received = 0


def _handler(signum, frame):
  global _signals_received
  _signals_received += 1
  if _signals_received == 1:
    print("Stop signal received: will checkpoint and exit at the next step", flush=True)


def install_signal_handlers():
  for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
    signal.signal(s, _handler)


class StopWatcher:
  """Answers two questions at the top of every training step, cheaply:
  should we stop now, and is a periodic resume checkpoint due?"""

  def __init__(self, stop_file=None, save_every_sec=None, check_every_sec=2.0):
    self.stop_file = stop_file
    self.save_every_sec = save_every_sec
    self.check_every_sec = check_every_sec
    self.last_save = time.time()
    self.last_check = 0.0

  def stop_requested(self):
    if _signals_received > 0:
      return True
    if self.stop_file is None:
      return False
    now = time.time()
    if now - self.last_check < self.check_every_sec:
      return False
    self.last_check = now
    return os.path.exists(self.stop_file)

  def save_due(self):
    return self.save_every_sec is not None and time.time() - self.last_save >= self.save_every_sec

  def mark_saved(self):
    self.last_save = time.time()


def _to_floats(values):
  """Pending train metrics (scalars and/or per-chunk arrays) as one flat list of floats."""
  if len(values) == 0:
    return []
  values = jax.device_get(values)
  return np.concatenate([np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in values]).tolist()


def save(path, it, state, train_metrics, early_stop_history, log_path):
  """state: pytree with the model, optimizer state and seeds (as in main.py's checkpoints)."""
  buf = io.BytesIO()
  eqx.tree_serialise_leaves(buf, state)
  with open(log_path, 'rb') as f:
    log_bytes = f.read()
  meta = {
    'iter': int(it),
    'state': buf.getvalue(),
    'train_metrics': {m: ([int(x) for x in v] if m == 'iter' else _to_floats(v))
                      for m, v in train_metrics.items()},
    'early_stop_history': [(int(a), float(b)) for a, b in early_stop_history],
    'log': log_bytes,
    'saved_at': time.time(),
  }
  tmp = path + '.tmp'
  with open(tmp, 'wb') as f:
    pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, path)


def load(path, template):
  """Returns the saved dict, with 'state' deserialised into the structure of `template`."""
  with open(path, 'rb') as f:
    meta = pickle.load(f)
  meta['state'] = eqx.tree_deserialise_leaves(io.BytesIO(meta['state']), template)
  return meta


def restore_log(log_path, log_bytes):
  tmp = log_path + '.tmp'
  with open(tmp, 'wb') as f:
    f.write(log_bytes)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, log_path)
