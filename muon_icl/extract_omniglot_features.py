"""Extract ResNet-18 features for augmented Omniglot, matching omni_features_extract.py.

The output files (and the class/exemplar layout inside them) are identical in structure to
those written by the original `omni_features_extract.py`:

  <out_dir>/omniglot_features_reordered.h5  ->  resnet18/224/feat  [12984, 20, 512]
  <out_dir>/omniglot_features_norotate.h5   ->  resnet18/224/feat  [ 1623, 20, 512]

What is the same as the original script:
  * Omniglot background + evaluation sets, in OmniglotFull order (background first).
  * Per-image transform: Resize(224) -> CenterCrop(224) -> Grayscale(3) -> ToTensor -> Normalize,
    then the 8 rotate/flip variants applied to the tensor (RotateAndFlipTransform order:
    rotations [0, 90, 180, 270] x flip [False, True]).
  * Augmented item k = original_index * 8 + variant.
  * Layout: feat[r, i] = augmented item (20 * r + i), i.e. the original script's
    Subset(arange(i, N, 20)) + stack(axis=1). NOTE: as a result, each "class" r is a chunk of
    20 consecutive augmented items (about 2.5 drawings of one character x all 8 orientations),
    not a single (character, orientation) pair. We keep this to match the released code.
  * Reordering into train/test classes and the "norotate" file (first 1623 classes).

What is different: each original image is transformed once (the original computes all 8
variants for every one of the 8 dataset items), and the forward pass can run on Apple MPS.

Usage:
  python extract_omniglot_features.py --raw_dir RAW --out_dir DATA
"""
import argparse
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as TF


ROTATIONS = [0, 90, 180, 270]
FLIPS = [False, True]
NUM_EXEMPLARS = 20


def eight_variants(x):
  """Same order as omniglot_dataset.RotateAndFlipTransform."""
  out = []
  for rotation in ROTATIONS:
    for flip in FLIPS:
      y = TF.rotate(x, rotation)
      if flip:
        y = TF.hflip(y)
      out.append(y)
  return out


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--raw_dir', required=True)
  parser.add_argument('--out_dir', required=True)
  parser.add_argument('--batch_size', type=int, default=512)
  parser.add_argument('--device', default=None)
  parser.add_argument('--limit', type=int, default=None, help='Debug: only process this many original images.')
  args = parser.parse_args()

  raw_dir = os.path.expanduser(args.raw_dir)
  out_dir = os.path.expanduser(args.out_dir)
  os.makedirs(out_dir, exist_ok=True)

  if args.device is not None:
    device = torch.device(args.device)
  elif torch.cuda.is_available():
    device = torch.device('cuda')
  elif torch.backends.mps.is_available():
    device = torch.device('mps')
  else:
    device = torch.device('cpu')
  print('device:', device)

  base_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
  ])

  # OmniglotFull order: background set first, then evaluation set.
  bkg = datasets.Omniglot(root=raw_dir, background=True, download=True, transform=None)
  evl = datasets.Omniglot(root=raw_dir, background=False, download=True, transform=None)
  n_orig = len(bkg) + len(evl)
  print('original images:', len(bkg), '+', len(evl), '=', n_orig)
  assert n_orig == 1623 * NUM_EXEMPLARS, n_orig

  def get_orig(idx):
    if idx < len(bkg):
      return bkg[idx][0]
    return evl[idx - len(bkg)][0]

  model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
  model.fc = nn.Identity()
  model.eval().to(device)

  n_use = n_orig if args.limit is None else args.limit
  feats = np.zeros((n_use * 8, 512), dtype=np.float32)

  start = time.time()
  buf, buf_k = [], []
  def flush():
    if not buf:
      return
    with torch.no_grad():
      out = model(torch.stack(buf).to(device)).float().cpu().numpy()
    feats[np.array(buf_k)] = out
    buf.clear()
    buf_k.clear()

  for idx in range(n_use):
    x = base_transform(get_orig(idx))
    for t, y in enumerate(eight_variants(x)):
      buf.append(y)
      buf_k.append(idx * 8 + t)
    if len(buf) >= args.batch_size:
      flush()
    if idx % 2000 == 0:
      print(f'{idx}/{n_use} originals, {time.time() - start:.0f}s', flush=True)
  flush()
  print(f'feature extraction done in {time.time() - start:.0f}s')

  if args.limit is not None:
    print('limit set: not writing output files')
    return

  # feat[r, i] = item 20*r + i  (matches Subset(arange(i, N, 20)) + stack(axis=1))
  all_feat = feats.reshape(-1, NUM_EXEMPLARS, 512)
  assert all_feat.shape == (12984, NUM_EXEMPLARS, 512), all_feat.shape

  train_class_inds = (np.arange(1600)[None, :] + (1623 * np.arange(8))[:, None]).reshape(-1)
  test_class_inds = (np.arange(1600, 1623)[None, :] + (1623 * np.arange(8))[:, None]).reshape(-1)
  reordered = np.concatenate([all_feat[train_class_inds], all_feat[test_class_inds]], axis=0)

  with h5py.File(os.path.join(out_dir, 'omniglot_features_reordered.h5'), 'w') as f:
    f.create_dataset('resnet18/224/feat', data=reordered)
  with h5py.File(os.path.join(out_dir, 'omniglot_features_norotate.h5'), 'w') as f:
    f.create_dataset('resnet18/224/feat', data=all_feat[:1623])
  print('wrote', out_dir)


if __name__ == '__main__':
  main()
