"""Load fixed FP32 training inputs without changing sampling or preprocessing."""
import json
from pathlib import Path

import numpy as np
import torch


def load_training_cache(directory, records, preprocessing_policy):
    directory = Path(directory).expanduser().resolve()
    metadata = json.loads((directory / "cache.json").read_text())
    expected_ids = [str(row["sample_id"]) for row in records]
    if metadata["preprocessing_policy"] != preprocessing_policy:
        raise ValueError("preprocessed cache policy differs from this dataset")
    if metadata["sample_ids"] != expected_ids:
        raise ValueError("preprocessed cache training sample order differs from this split")
    tensors = {}
    for modality in ("audio", "visual"):
        # Copy-on-write mapping shares pages across loader workers while keeping
        # the cache file immutable if a consumer modifies a returned view.
        values = np.load(str(directory / (modality + ".npy")), mmap_mode="c", allow_pickle=False)
        if values.dtype != np.float32 or list(values.shape) != metadata["shapes"][modality]:
            raise ValueError("preprocessed cache tensor dtype/shape differs from its metadata")
        if len(values) != len(expected_ids):
            raise ValueError("preprocessed cache tensor count differs from this split")
        tensors[modality] = torch.from_numpy(values)
    return tensors
