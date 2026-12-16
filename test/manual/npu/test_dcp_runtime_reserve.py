"""CPU checks for the bounded DCP runtime headroom."""

import ast
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dcp_extend_gather import dcp_packed_gather_capacity

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "python/sglang/srt/hardware_backend/npu/attention/dcp_memory.py"


class TestReserve(unittest.TestCase):
    def reserve(self, *, ep=1, streamed=False, mode=0, a5=False, workspace_gib=12):
        flags = {
            "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": 8192,
            "SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB": workspace_gib,
        }
        envs = SimpleNamespace(
            **{k: SimpleNamespace(get=lambda v=v: v) for k, v in flags.items()}
        )
        projection = torch.empty(1, dtype=torch.bfloat16)
        layer = SimpleNamespace(
            use_dsa=True,
            o_proj=SimpleNamespace(output_size=7168),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            moe_ep_size=ep,
            hidden_size=6144,
            num_experts=256,
        )
        setattr(layer, "w_vc_stream_shard" if streamed else "w_vc_qrep", projection)
        namespace = dict(
            envs=envs,
            DCP_EXTEND_GATHER_PIECE_ROWS=262144,
            dcp_packed_gather_capacity=dcp_packed_gather_capacity,
            logging=logging,
            is_ascend_950=lambda: a5,
            megamoe_local_projection_enabled=lambda: False,
            get_exec=lambda: SimpleNamespace(moe=SimpleNamespace(fuseep_mode=mode)),
            get_parallel=lambda: SimpleNamespace(
                attn_tp_size=16, dcp_size=16, moe_ep_size=ep
            ),
        )
        tree = ast.parse(SOURCE.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(
            compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"),
            namespace,
        )
        buffer = SimpleNamespace(get_low_latency_rdma_size_hint=lambda *args: 512 << 20)
        with patch.dict(sys.modules, {"deep_ep": SimpleNamespace(Buffer=buffer)}):
            return namespace["runtime_gather_reserve_bytes"](
                SimpleNamespace(modules=lambda: [layer]),
                8192,
                context_tokens=1048576,
                prefill_requests=1,
            )

    def test_streamed_projection_still_reserves_runtime_storage(self):
        self.assertGreater(self.reserve(streamed=True), 1 << 30)
        self.assertEqual(self.reserve(streamed=True), self.reserve())

    def test_ep_native_headroom_and_prefetch_lifetimes(self):
        self.assertEqual(self.reserve(ep=16) - self.reserve(), 1 << 30)
        packed_bytes = 2 * 1048576 * (512 + 64) * 2
        self.assertGreater(self.reserve(), packed_bytes)

    def test_a5_megamoe_reserves_workspace_in_addition_to_communication(self):
        baseline = self.reserve()
        self.assertEqual(self.reserve(ep=8, mode=3) - baseline, (1 << 30) + (512 << 20))
        self.assertEqual(
            self.reserve(ep=8, mode=3, a5=True) - baseline, (12 << 30) + (512 << 20)
        )
        self.assertEqual(
            self.reserve(ep=8, mode=3, a5=True, workspace_gib=16) - baseline,
            (16 << 30) + (512 << 20),
        )
        with self.assertRaisesRegex(ValueError, "WORKSPACE_GIB must be positive"):
            self.reserve(ep=8, mode=3, a5=True, workspace_gib=0)


if __name__ == "__main__":
    unittest.main()
