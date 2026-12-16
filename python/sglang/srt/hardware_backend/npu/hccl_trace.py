"""Opt-in tracing for eager Ascend collective diagnostics."""

import logging
import traceback
from contextlib import contextmanager
from itertools import count
from pathlib import PurePath

import torch

logger = logging.getLogger(__name__)
_sequence = count(1)


@contextmanager
def trace_hccl(operation, group, tensor, layer=None):
    sequence = next(_sequence)
    tag = f"HCCL_TRACE rank={group.rank} seq={sequence} op={operation}"
    # AllReduce is shared by several model paths, so retain the leading caller.
    if operation == "all_reduce":
        frames = traceback.extract_stack(limit=24)[:-2]
        caller = " <- ".join(
            f"{PurePath(frame.filename).name}:{frame.lineno}:{frame.name}"
            for frame in reversed(frames)
            if "/sglang/" in frame.filename
        )
    else:
        caller = "-"
    logger.info(
        "%s enter group=%s members=%s shape=%s dtype=%s layer=%s caller=%s",
        tag,
        group.unique_name,
        group.ranks,
        tuple(tensor.shape),
        tensor.dtype,
        layer,
        caller,
    )
    yield
    logger.info("%s host_return", tag)
    # A native call can return before its work completes on the device.
    torch.npu.synchronize(tensor.device)
    logger.info("%s device_done", tag)
