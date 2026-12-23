# SPDX-License-Identifier: Apache-2.0
"""CPU tests of FlashInfer binding, pure decode routing and weight refresh."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ops import o_proj_allreduce
from vllm_ascend.ops.linear import AscendRowParallelLinear
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_static import AscendW8A8LinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.worker.v2 import o_proj


def _layer(dynamic=True):
    layer = object.__new__(AscendRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.prefix = "self_attn.o_proj"
    layer.custom_op = layer.bias = layer.out_dtype = None
    layer.input_is_parallel = layer.reduce_results = layer.return_bias = True
    layer.skip_bias_add = False
    layer.tp_rank, layer.tp_size = 0, 2
    layer.input_size_per_partition, layer.output_size = 64, 256
    layer.params_dtype = torch.bfloat16
    layer.weight = torch.zeros(64, 256, dtype=torch.int8)
    if dynamic:
        scheme = AscendW8A8DynamicLinearMethod()
        layer.weight_scale = torch.ones(256, dtype=torch.bfloat16)
    else:
        scheme = object.__new__(AscendW8A8LinearMethod)
        scheme.quant_method = "ascend"
        layer.aclnn_input_scale_reciprocal = torch.ones(64)
        layer.aclnn_input_offset = torch.zeros(64)
        layer.deq_scale = torch.ones(256)
        layer.quant_bias = torch.zeros(256, dtype=torch.int32)
    layer.quant_method = AscendLinearMethod(scheme)
    return layer


class TestOProjFusion(unittest.TestCase):
    def setUp(self):
        tp = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
        with patch.object(o_proj, "get_tp_group", return_value=tp):
            self.fusion = o_proj.OProjFusion(8)
        self.ctx = Mock(graph_supported=True, graph_world=None)
        self.ctx.available.return_value = True
        self.backend = SimpleNamespace(
            KERNEL_ID="mock-o-proj",
            OProjHcclContext=lambda: self.ctx,
            supports_shape=lambda k, n: (k, n) == (64, 256),
            pack_weight=lambda weight: weight.flatten().clone(),
        )
        self.api = SimpleNamespace(o_proj_allreduce=Mock())
        self.config = SimpleNamespace(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
        )
        self.runner = SimpleNamespace(
            o_proj_fusion=self.fusion,
            compilation_config=self.config,
            speculative_config=None,
            pcp_manager=None,
            _is_diffusion_gemma=False,
        )

    def graph_manager(self):
        manager = object.__new__(o_proj.OProjDecodeDispatch)
        manager.cudagraph_mode = self.config.cudagraph_mode
        manager.model_runner = self.runner
        return manager

    def bind(self, layer, votes=lambda value: [value, value]):
        model = SimpleNamespace(named_modules=lambda: [(layer.prefix, layer)])
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(compilation_config=self.config),
            device=layer.weight.device,
            get_model=lambda: model,
            model_memory_usage=0,
        )
        modules = {"flashinfer": self.api, "flashinfer.ascendc.gemm.o_proj_allreduce.runner": self.backend}
        with (
            patch.dict(sys.modules, modules),
            patch.object(o_proj, "enable_sp", return_value=False),
            patch.object(o_proj, "oproj_tp_enable", return_value=False),
            patch.object(o_proj, "get_ascend_config") as ascend_config,
            patch.object(o_proj, "in_the_same_node_as", return_value=[True, True]),
            patch.object(torch.npu, "memory_allocated", return_value=0),
            patch.object(self.fusion, "_gather", side_effect=votes),
            patch.object(o_proj_allreduce.torch_npu, "get_npu_format", return_value=2),
        ):
            ascend_config.return_value.quantized_all_reduce_config.enable = False
            return self.fusion.bind(runner)

    def test_requires_new_api_and_agreement_before_communication(self):
        layer = _layer()
        with patch.object(self, "api", SimpleNamespace()):
            self.assertFalse(self.bind(layer))
        self.config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        self.ctx.graph_supported = False
        self.assertFalse(self.bind(layer))
        self.ctx.graph_supported = True
        self.ctx.graph_world = 4
        self.assertFalse(self.bind(layer))
        self.ctx.graph_world = 2
        self.assertFalse(self.bind(layer, lambda plan: [plan, []]))
        self.ctx.init_comm.assert_not_called()
        self.assertIsNone(layer.custom_op)

    def test_peer_setup_failure_prevents_publish(self):
        layer = _layer()
        self.ctx.root_info.return_value = b"root"
        votes = iter(([True, True], [b"root", None], [True, False]))
        self.assertFalse(self.bind(layer, lambda value: [value, value] if isinstance(value, list) else next(votes)))
        self.ctx.connect.assert_not_called()
        self.ctx.close.assert_called_once()
        self.assertIsNone(layer.custom_op)

    def test_only_unpadded_eager_decode_consumes_prepared_input(self):
        layer = _layer()
        self.assertTrue(self.bind(layer))
        self.api.o_proj_allreduce.side_effect = lambda x, weight, scale, *args, out, **kw: out.copy_(scale[:, None])
        with patch.object(o_proj_allreduce, "_native_projection", return_value=(None, None)):
            for rows, prefill, padding, expected in (
                (1, False, 0, True),
                (8, False, 0, True),
                (9, False, 0, False),
                (1, True, 0, False),
                (3, True, 0, False),
                (3, False, 1, False),
            ):
                state = SimpleNamespace(has_prefill=prefill, num_draft_tokens_np=None)
                batch = SimpleNamespace(
                    num_reqs=rows, num_tokens=rows, num_tokens_after_padding=rows + padding, num_draft_tokens=0
                )
                desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, rows + padding, rows)
                scale = torch.arange(1, rows + 1, dtype=torch.float32)
                x = PreparedLinearInput(torch.ones(rows, 64, dtype=torch.int8), scale, torch.bfloat16)
                with self.subTest(rows=rows, prefill=prefill, padding=padding), self.fusion.step(rows, False, False):
                    self.fusion.prepare_dispatch(self.runner, state, 1)
                    self.fusion.prepare_decode(self.runner, batch, desc)
                    out, _ = layer.custom_op.apply(x)
                    if expected:
                        torch.testing.assert_close(out, scale.bfloat16()[:, None].expand(rows, 256))
                    else:
                        self.assertIsNone(out)
                self.assertFalse(self.fusion.is_decode())
        self.assertEqual(self.api.o_proj_allreduce.call_count, 2)
        self.assertEqual(self.api.o_proj_allreduce.call_args.kwargs["kernel_id"], self.backend.KERNEL_ID)

    def test_padded_full_graph_requires_pure_decode(self):
        self.config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        self.assertTrue(self.bind(_layer()))
        manager = self.graph_manager()
        for rows, bucket, prefill in ((3, 4, False), (5, 8, False), (6, 8, False), (7, 8, False), (3, 4, True)):
            state = SimpleNamespace(has_prefill=prefill, num_draft_tokens_np=None)
            desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, bucket, bucket)
            with (
                self.subTest(rows=rows, prefill=prefill),
                self.fusion.step(rows, False, False),
                patch.object(o_proj.ModelAclGraphManager, "dispatch", return_value=desc),
            ):
                self.fusion.prepare_dispatch(self.runner, state, 1)
                selected = manager.dispatch(rows, rows, 1, 0)
                if prefill:
                    self.assertEqual(selected.cg_mode, CUDAGraphMode.NONE)
                    continue
                self.assertIs(selected, desc)
                batch = SimpleNamespace(
                    num_reqs=rows, num_tokens=rows, num_tokens_after_padding=bucket, num_draft_tokens=0
                )
                self.fusion.prepare_decode(self.runner, batch, selected)
                self.assertTrue(self.fusion.is_decode())

    def test_capture_requires_full_recording_and_resets_warmup_stream(self):
        self.config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        self.assertTrue(self.bind(_layer()))
        forward = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
        extra = SimpleNamespace(capturing=False, is_draft_model=False, num_tokens=1)
        with (
            patch.object(o_proj.torch.npu, "synchronize"),
            patch.object(o_proj, "is_forward_context_available", return_value=True),
            patch.object(o_proj, "get_forward_context", return_value=forward),
            patch.object(o_proj, "_EXTRA_CTX", extra),
        ):
            self.fusion.prepare_graph_capture()
            self.ctx.reset_stream.assert_called_once()
            self.assertFalse(self.fusion.capture_enabled())
            extra.capturing = True
            self.assertTrue(self.fusion.capture_enabled())
            forward.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
            self.assertFalse(self.fusion.capture_enabled())

    def test_reload_updates_graph_storage_and_invalidates_stale_replay(self):
        layer = _layer(dynamic=False)
        self.config.cudagraph_mode = CUDAGraphMode.FULL
        self.assertTrue(self.bind(layer))
        op = layer.custom_op
        buffers = op.weight, op.scale, op.offset, op.deq_scale, op.quant_bias
        layer.weight = torch.full_like(layer.weight, 5)
        layer.aclnn_input_scale_reciprocal.fill_(16)
        layer.aclnn_input_offset.fill_(-3)
        layer.deq_scale.fill_(0.25)
        layer.quant_bias.fill_(11)
        with (
            patch.object(o_proj_allreduce.torch_npu, "get_npu_format", return_value=2),
            patch.object(self.fusion, "_gather", side_effect=lambda ready: [ready, True]),
        ):
            self.fusion.refresh()
        for buffer, expected in zip(buffers, (5, 16, -3, 0.25, 11)):
            self.assertTrue(torch.all(buffer == expected))

        manager = self.graph_manager()
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, 4)
        with (
            patch.object(o_proj.ModelAclGraphManager, "dispatch", return_value=desc),
            patch.object(o_proj.torch.npu, "synchronize"),
            patch.object(o_proj.torch.distributed, "monitored_barrier"),
            patch.object(self.fusion, "_gather", return_value=[True, False]),
            self.fusion.step(4, False, False),
        ):
            self.assertEqual(manager.dispatch(4, 4, 1, 0).cg_mode, CUDAGraphMode.NONE)
            self.fusion.decode.set(True)
            self.assertIs(manager.dispatch(4, 4, 1, 0), desc)
            self.fusion.refresh()
            self.assertIsNone(layer.custom_op)
            self.assertEqual(manager.dispatch(4, 4, 1, 0).cg_mode, CUDAGraphMode.NONE)
            self.assertEqual(manager.dispatch(3, 3, 1, 0).cg_mode, CUDAGraphMode.NONE)
