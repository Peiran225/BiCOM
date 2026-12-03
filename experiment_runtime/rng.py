"""Capture and restore process RNG state used by deterministic resume."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": None,
        "torch_cuda_device_count": 0,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [value.cpu() for value in torch.cuda.get_rng_state_all()]
        state["torch_cuda_device_count"] = torch.cuda.device_count()
    return state


def restore_rng_state(state: Mapping[str, Any], strict_cuda: bool = True) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = required.difference(state)
    if missing:
        raise ValueError("RNG state is missing fields: {}".format(sorted(missing)))

    torch.backends.cudnn.benchmark = bool(state.get("cudnn_benchmark", False))
    torch.backends.cudnn.deterministic = bool(state.get("cudnn_deterministic", True))
    torch.use_deterministic_algorithms(bool(state.get("deterministic_algorithms", False)))
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(torch.as_tensor(state["torch_cpu"], dtype=torch.uint8).cpu())

    cuda_states = state.get("torch_cuda")
    if cuda_states is not None:
        if not torch.cuda.is_available():
            if strict_cuda:
                raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
            return
        expected = int(state.get("torch_cuda_device_count", len(cuda_states)))
        if strict_cuda and torch.cuda.device_count() != expected:
            raise RuntimeError(
                "CUDA device count differs from checkpoint: {} != {}".format(
                    torch.cuda.device_count(), expected
                )
            )
        if strict_cuda and len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError("CUDA RNG state count does not match visible devices")
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])
