"""Materialize the existing deterministic IEMF31 train preprocessing in FP32."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from dataloader.kinetics_sounds_iemf31_v1 import (
    KineticsSoundsIEMF31DataGate, PREPROCESSING_POLICY,
    preprocess_audio, preprocess_visual,
)

_arrays = None


def initialize(directory):
    global _arrays
    torch.set_num_threads(1)
    _arrays = {m: np.load(str(Path(directory) / (m + '.npy')), mmap_mode='r+')
               for m in ('audio', 'visual')}


def build_one(item):
    index, audio_path, visual_path = item
    _arrays['audio'][index] = preprocess_audio(audio_path).numpy()
    _arrays['visual'][index] = preprocess_visual(visual_path).numpy()
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    gate = KineticsSoundsIEMF31DataGate(args.data_root)
    rows = gate.records('train')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    shapes = {
        'audio': (len(rows), *preprocess_audio(str(gate.audio_path(rows[0]))).shape),
        'visual': (len(rows), *preprocess_visual(str(gate.visual_path(rows[0]))).shape),
    }
    required = sum(int(np.prod(s)) * 4 for s in shapes.values())
    stat = os.statvfs(str(output))
    if required + 2 * 1024**3 > stat.f_bavail * stat.f_frsize:
        raise RuntimeError('Insufficient space for the complete FP32 input cache')
    for modality, shape in shapes.items():
        a = np.lib.format.open_memmap(str(output / (modality + '.npy')),
                                     mode='w+', dtype=np.float32, shape=shape)
        del a
    items = [(i, str(gate.audio_path(row)), str(gate.visual_path(row)))
             for i, row in enumerate(rows)]
    print(json.dumps({'kind': 'cache_start', 'samples': len(rows),
                      'gib': required / 1024**3, 'shapes': shapes}), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(output),)) as pool:
        for count, _ in enumerate(pool.map(build_one, items, chunksize=8), 1):
            if count % 512 == 0:
                print(json.dumps({'kind': 'cache_progress', 'samples': count,
                                  'seconds': time.perf_counter() - start}), flush=True)
    arrays = {m: np.load(str(output / (m + '.npy')), mmap_mode='r+') for m in shapes}
    for a in arrays.values():
        a.flush()
    # Verify spread-out real inputs before publishing the cache metadata.
    indices = np.linspace(0, len(rows) - 1, 32, dtype=int)
    for i in indices:
        row = rows[i]
        assert np.array_equal(arrays['audio'][i], preprocess_audio(str(gate.audio_path(row))).numpy())
        assert np.array_equal(arrays['visual'][i], preprocess_visual(str(gate.visual_path(row))).numpy())
    metadata = {'preprocessing_policy': PREPROCESSING_POLICY,
                'sample_ids': [r['sample_id'] for r in rows],
                'shapes': {m: list(s) for m, s in shapes.items()},
                'verified_samples_per_modality': len(indices),
                'build_seconds': time.perf_counter() - start}
    (output / 'cache.json').write_text(json.dumps(metadata) + '\n')
    print(json.dumps({'kind': 'cache_complete', 'seconds': metadata['build_seconds'],
                      'verified_per_modality': len(indices)}), flush=True)


if __name__ == '__main__':
    main()
