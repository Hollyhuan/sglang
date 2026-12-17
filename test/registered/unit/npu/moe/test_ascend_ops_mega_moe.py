import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUW4A4MXFP4MoEMethod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestAscendOpsMegaMoE(unittest.TestCase):
    def test_arch35_w4a4_uses_fp4_dispatch_and_weight_types(self):
        kernel = object.__new__(NPUW4A4MXFP4MoEMethod)
        layer = SimpleNamespace(w13_kernel=kernel, w2_kernel=kernel)
        config = SimpleNamespace(
            layer=layer,
            activation="silu",
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            swiglu_limit=None,
        )
        x = torch.ones((2, 64), dtype=torch.bfloat16)
        ids = torch.tensor([[0], [1]], dtype=torch.int32)
        weights = torch.ones((2, 1), dtype=torch.float32)
        state = SimpleNamespace(topk_ids=ids, topk_weights=weights, buffer_capacity=8)
        expert_weight = torch.ones((1, 1, 1), dtype=torch.uint8)
        expert_scale = torch.ones((1, 1, 1, 2), dtype=torch.uint8)
        captured = {}

        def get_buffer(_layer, _x, _config, _state, quant_mode, quant_dtype):
            captured["quant_mode"] = quant_mode
            captured["quant_dtype"] = quant_dtype
            return object()

        def fake_mega_moe(**kwargs):
            captured["kwargs"] = kwargs
            return torch.ones_like(x), None

        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.quantization.dtype_utils._get_float4_e2m1fn_x2_dtype",
                return_value=296,
            ),
            patch.object(
                mega_moe,
                "_mega_moe_ops",
                return_value=(fake_mega_moe, Mock()),
            ),
            patch.object(
                mega_moe,
                "_arch35_expert_args",
                side_effect=[
                    ([expert_weight], [expert_scale], None),
                    ([expert_weight], [expert_scale], None),
                ],
            ),
            patch.object(
                mega_moe,
                "_prepare_inputs",
                return_value=(x, ids, weights, None),
            ),
            patch.object(mega_moe, "_get_symm_buffer", side_effect=get_buffer),
        ):
            result = mega_moe.run_mega_moe(x, config, state)

        self.assertEqual(captured["quant_mode"], 4)
        self.assertEqual(captured["quant_dtype"], 296)
        self.assertEqual(captured["kwargs"]["weight1_type"], 296)
        self.assertEqual(captured["kwargs"]["weight2_type"], 296)
        self.assertIsNone(captured["kwargs"]["x_active_mask"])
        torch.testing.assert_close(result, torch.ones_like(x))

    def test_symmetric_buffer_rejects_mixed_layer_geometry(self):
        class FakeGroup:
            def _get_backend(self, _device):
                return SimpleNamespace(
                    get_hccl_comm_name=lambda _rank, init_comm=True: "hccl-comm"
                )

        group = FakeGroup()
        buffers = {}
        state = SimpleNamespace(
            group=group,
            topk_ids=torch.zeros((1, 2), dtype=torch.int32),
            buffer_capacity=16,
        )
        first = SimpleNamespace(
            num_experts=8, hidden_size=64, intermediate_size_per_partition=128
        )
        second = SimpleNamespace(
            num_experts=8, hidden_size=64, intermediate_size_per_partition=256
        )
        x = torch.empty((1, 64), dtype=torch.bfloat16)
        buffer_factory = Mock(return_value=object())

        with (
            patch.object(
                mega_moe, "_mega_moe_ops", return_value=(Mock(), buffer_factory)
            ),
            patch.object(mega_moe, "get_buffer", return_value=buffers),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            first_layer = SimpleNamespace(dispatcher=SimpleNamespace())
            mega_moe._get_symm_buffer(
                first_layer, x, first, state, 4, torch.float8_e4m3fn
            )
            second_layer = SimpleNamespace(dispatcher=SimpleNamespace())
            with self.assertRaisesRegex(ValueError, "identical symmetric buffer"):
                mega_moe._get_symm_buffer(
                    second_layer, x, second, state, 4, torch.float8_e4m3fn
                )

        buffer_factory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
