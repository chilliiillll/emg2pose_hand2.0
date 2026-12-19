"""Verify the archived P0 protocol and rebuild missing drive arrays on AutoDL."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from paired_eval import ARCHIVE, digest
from scripts.p0_common import build_cache


def main():
    cache = Path(os.environ['CACHE'])
    ref = json.loads((ARCHIVE / 'recordings.json').read_text())
    manifest = json.loads((cache / 'drives/manifest.json').read_text())
    if manifest != ref:
        raise ValueError('P0 protocol differs from archived recordings.json')
    gate = torch.load(os.environ['RIDGE'], map_location='cpu', weights_only=True)
    if gate['checkpoint_sha256'] != ref['checkpoint_sha256']:
        raise ValueError('Gate trained with different B-match checkpoint')
    files = [cache / 'drives' / f"{e['id']:04d}.npz" for e in ref['entries']]
    if not all(f.is_file() for f in files):
        source = Path(os.environ['WORK']) / 'checkpoints/bestb.ckpt'
        data = Path(os.environ['DATA'])
        if digest(source) != ref['checkpoint_sha256'] or digest(data / 'metadata.csv') != ref['metadata_sha256']:
            raise ValueError('B-match source or dataset metadata differs from P0')
        build_cache(SimpleNamespace(output=cache, checkpoint=source, data_root=data,
                    sessions=len(files), device=ref['device'], read_workers=4, encoder_chunk=2048))
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            n = int(z['lengths'].sum())
            if n:
                for k, width in [('drive',40), ('truth',20), ('gru',20)]:
                    if z[k].shape != (n,width) or not np.isfinite(z[k]).all():
                        raise ValueError(f'Invalid {k} in {path}')
    print(f'Validated {len(files)} P0 recordings', flush=True)


if __name__ == '__main__':
    main()
