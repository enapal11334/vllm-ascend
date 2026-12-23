# SPDX-License-Identifier: Apache-2.0
"""Bind FlashInfer W8A8 output projections and select pure decode batches."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import timedelta
from functools import partial
from typing import Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.compilation import CompilationMode
from vllm.distributed.parallel_state import get_tp_group, in_the_same_node_as
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, get_mrv2_draft_routing_config
from vllm_ascend.ops.o_proj_allreduce import W8A8OProjAllReduceOp
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD, enable_sp, oproj_tp_enable
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

O_PROJ_MAX_BATCH_SIZE = 8


class OProjFusion:
    """Coordinate FlashInfer preparation once per model through the TP CPU group."""

    @staticmethod
    def eligible(config: VllmConfig) -> bool:
        quant = getattr(config, "quant_config", None)
        if quant is None or quant.get_name() not in (ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD):
            return False
        parallel = config.parallel_config
        compilation = config.compilation_config
        graph_mode = compilation.cudagraph_mode or CUDAGraphMode.NONE
        if (
            config.model_config.dtype != torch.bfloat16
            or parallel.tensor_parallel_size not in (2, 4, 8, 16)
            or config.model_config.enable_sleep_mode
            or compilation.mode not in (CompilationMode.NONE, CompilationMode.VLLM_COMPILE)
            or (graph_mode == CUDAGraphMode.NONE and compilation.mode != CompilationMode.NONE)
            # Fault recovery requires every graph to accept dummy verification batches.
            or (
                graph_mode != CUDAGraphMode.NONE
                and (
                    not graph_mode.has_full_cudagraphs()
                    or parallel.data_parallel_size != 1
                    or getattr(parallel, "use_ubatching", False)
                    or getattr(parallel, "enable_fault_tolerance", False)
                )
            )
            or config.speculative_config is not None
            or config.lora_config is not None
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            return False
        # Skip initialization when ModelSlim already rules out every o_proj.
        description = getattr(quant, "quant_description", None)
        if isinstance(description, dict):
            modes = [value for key, value in description.items() if key.endswith(".o_proj.weight")]
            if modes and not any(mode in ("W8A8", "W8A8_DYNAMIC", "W8A8_MIX") for mode in modes):
                return False
        return True

    @classmethod
    def create(cls, config: VllmConfig) -> "OProjFusion | None":
        if not cls.eligible(config):
            return None
        return cls(min(O_PROJ_MAX_BATCH_SIZE, config.scheduler_config.max_num_seqs))

    def __init__(self, max_batch_size: int):
        self.tp = get_tp_group()
        self.ops: list[W8A8OProjAllReduceOp] = []
        self.max_batch_size = max_batch_size
        self.decode: ContextVar[bool | None] = ContextVar("o_proj_decode", default=None)

    def _gather(self, value) -> list[Any]:
        peers: list[Any] = [None] * self.tp.world_size
        torch.distributed.all_gather_object(peers, value, group=self.tp.cpu_group)
        return peers

    def _connect(self) -> bool:
        """All peers must finish each phase before entering the next HCCL operation."""
        rank = self.tp.rank_in_group
        root = None
        if rank == 0:
            try:
                root = self.ctx.root_info()
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Cannot create o_proj HCCL root info: %s", exc)
        root = self._gather(root)[0]
        if root is None:
            return False
        for operation, args in (
            (self.ctx.init_comm, (rank, self.tp.world_size, root)),
            (self.ctx.connect, ()),
        ):
            try:
                operation(*args)
                ready = True
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Cannot prepare o_proj HCCL on TP rank %d: %s", rank, exc)
                ready = False
            if not all(self._gather(ready)):
                self.ctx.close()
                return False
        return True

    def _eligible_layers(self, model, device, config: VllmConfig):
        # The installed wheel can predate the operator, or be built for a different SoC.
        from flashinfer import o_proj_allreduce
        from flashinfer.ascendc.gemm.o_proj_allreduce.runner import (
            KERNEL_ID,
            OProjHcclContext,
            pack_weight,
            supports_shape,
        )

        if enable_sp(config) or oproj_tp_enable() or get_ascend_config().quantized_all_reduce_config.enable:
            return []
        self.ctx = OProjHcclContext()
        if not self.ctx.available():
            return []
        if config.compilation_config.cudagraph_mode not in (None, CUDAGraphMode.NONE):
            if not self.ctx.graph_supported or self.ctx.graph_world not in (None, self.tp.world_size):
                return []
        # The selected runner must own this context's HCCL window.
        self.project = partial(o_proj_allreduce, kernel_id=KERNEL_ID)
        self.pack_weight = pack_weight
        layers = []
        registered = config.compilation_config.static_forward_context
        for name, layer in model.named_modules():
            if (
                not name.endswith(".o_proj")
                or getattr(layer, "custom_op", None) is not None
                or getattr(getattr(layer, "weight", None), "device", None) != device
                or (name in registered and registered[name] is not layer)
            ):
                continue
            mode = W8A8OProjAllReduceOp.mode_for(layer, self.tp.rank_in_group, self.tp.world_size)
            if mode is not None and supports_shape(*layer.weight.shape):
                layers.append((name, layer, mode))
        return layers

    def bind(self, runner) -> bool:
        config = runner.vllm_config
        try:
            layers = self._eligible_layers(runner.get_model(), runner.device, config)
            plan = [(name, tuple(layer.weight.shape), mode) for name, layer, mode in layers]
        except ImportError:
            plan = []
        except (AttributeError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Cannot prepare FlashInfer o_proj on TP rank %d: %s", self.tp.rank_in_group, exc)
            plan = []
        # An unavailable rank must still vote to avoid stranding peers in initialization.
        plans = self._gather(plan)
        if not plan or any(peer != plan for peer in plans) or not all(in_the_same_node_as(self.tp.cpu_group, 0)):
            return False
        before = torch.npu.memory_allocated(runner.device)
        try:
            self.ops = [W8A8OProjAllReduceOp(layer, mode, self, name) for name, layer, mode in layers]
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Cannot pack o_proj weights on TP rank %d: %s", self.tp.rank_in_group, exc)
            self.ops = []
        if not all(self._gather(bool(self.ops))) or not self._connect():
            self.ops.clear()
            return False
        # The parent already measured the model. Account for packed copies before KV cache sizing.
        runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - before
        for op in self.ops:
            op.layer.custom_op = op
            if config.compilation_config.mode == CompilationMode.VLLM_COMPILE:
                # A compiled caller may still need the original layer after a reload.
                config.compilation_config.static_forward_context[op.layer_name] = op.layer
        logger.info("Bound FlashInfer o_proj + AllReduce to %d W8A8 layers for decode.", len(self.ops))
        return True

    def is_decode(self) -> bool:
        return bool(self.ops) and self.decode.get() is True and get_mrv2_draft_routing_config() is None

    def capture_enabled(self) -> bool:
        # ModelWithContext marks the actual FULL recording, excluding warmup.
        return (
            bool(self.ops)
            and is_forward_context_available()
            and _EXTRA_CTX.capturing is True
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            and not _EXTRA_CTX.is_draft_model
            and get_mrv2_draft_routing_config() is None
            and 1 <= (_EXTRA_CTX.num_tokens or 0) <= self.max_batch_size
        )

    @contextmanager
    def step(self, num_tokens: int, dummy_run: bool, is_profile: bool):
        # None excludes this step. Dispatch runs before prepare_inputs.
        candidate = not dummy_run and not is_profile and 1 <= num_tokens <= self.max_batch_size
        token = self.decode.set(False if candidate else None)
        try:
            yield
        finally:
            self.decode.reset(token)

    def prepare_dispatch(self, runner, state, uniform_token_count: int | None) -> None:
        # vLLM also considers a one-token prompt tail eligible for a decode graph.
        if self.decode.get() is not None:
            self.decode.set(
                state is not None
                and uniform_token_count == 1
                and not state.has_prefill
                and state.num_draft_tokens_np is None
                and runner.speculative_config is None
                and runner.pcp_manager is None
                and not runner._is_diffusion_gemma
            )

    def prepare_decode(self, runner, batch, desc: BatchExecutionDescriptor) -> None:
        if not self.decode.get():
            return
        config = runner.compilation_config
        eager = (
            config.mode == CompilationMode.NONE
            and config.cudagraph_mode == CUDAGraphMode.NONE
            and desc.cg_mode == CUDAGraphMode.NONE
            and batch.num_tokens == batch.num_tokens_after_padding
        )
        full = (
            desc.cg_mode == CUDAGraphMode.FULL
            and batch.num_tokens_after_padding == desc.num_tokens <= self.max_batch_size
        )
        # A graph-mode miss must use the native path on the serving stream.
        self.decode.set((eager or full) and batch.num_reqs == batch.num_tokens and batch.num_draft_tokens == 0)

    def prepare_graph_capture(self) -> None:
        if self.ops:
            torch.npu.synchronize()
            self.ctx.reset_stream()

    def refresh(self) -> None:
        if not self.ops:
            return
        try:
            ready = all(op.compatible() for op in self.ops)
            if ready:
                for op in self.ops:
                    op.refresh()
        except (AttributeError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Cannot refresh o_proj weights on TP rank %d: %s", self.tp.rank_in_group, exc)
            ready = False
        # Never replay old packed weights when any rank cannot refresh its buffers.
        if not all(self._gather(ready)):
            logger.warning("Disabling FlashInfer o_proj on all ranks after a weight change.")
            self.close()

    def close(self) -> None:
        if not self.ops:
            return
        torch.npu.synchronize()
        for op in self.ops:
            if op.layer.custom_op is op:
                op.layer.custom_op = None
        self.ops.clear()
        # No rank may destroy its window while a peer still has device work in flight.
        torch.distributed.monitored_barrier(group=self.tp.cpu_group, timeout=timedelta(seconds=20), wait_all_ranks=True)
        self.ctx.close()


class OProjDecodeDispatch(ModelAclGraphManager):
    """Use the standard ACL graphs, restricting replay of fused FULL buckets."""

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs) -> BatchExecutionDescriptor:
        desc = super().dispatch(num_reqs, num_tokens, uniform_token_count, *args, **kwargs)
        fusion = self.model_runner.o_proj_fusion
        # Replay bypasses the Python operator. A prompt tail can look like decode,
        # and an invalidated graph still holds the address of the old HCCL window.
        # Projection and TP reduction are row-wise, so padding does not affect live rows.
        if (
            desc.cg_mode != CUDAGraphMode.FULL
            or not 1 <= desc.num_tokens <= fusion.max_batch_size
            or (fusion.is_decode() and num_reqs == num_tokens <= desc.num_tokens)
        ):
            return desc
        if self.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE:
            return super().dispatch(num_reqs, num_tokens, None, num_active_loras=desc.num_active_loras)
        return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs)
