# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest
import torch

import vllm.envs as envs
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionMetadataBuilder,
    _fa2_decode_num_splits,
    _fa2_num_splits_heuristic,
)


@pytest.mark.parametrize(
    "num_reqs,seq_len,num_heads_kv,head_dim,max_splits,expected",
    [
        (1, 4096, 8, 128, 32, 4),
        (2, 4096, 8, 128, 32, 2),
        (4, 4096, 8, 128, 32, 2),
        (3, 4096, 8, 128, 32, 5),
        (1, 4096, 4, 128, 32, 8),
        (2, 4096, 4, 128, 32, 4),
        (1, 4096, 1, 128, 32, 32),
        (2, 4096, 1, 128, 32, 16),
        (1, 128, 8, 128, 32, 1),
        (1, 4096, 8, 256, 32, 4),
        (1, 4096, 8, 32, 32, 0),
        (1, 4096, 8, 128, 2, 2),
        (1, 4096, 8, 128, 1, 1),
    ],
)
def test_fa2_decode_splits_sm89(
    num_reqs, seq_len, num_heads_kv, head_dim, max_splits, expected
):
    assert (
        _fa2_decode_num_splits(
            num_reqs=num_reqs,
            seq_len=seq_len,
            num_heads_q=16,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            max_splits=max_splits,
            num_sms=34,
            smem_per_sm=102400,
            regs_per_sm=65536,
            max_threads_per_sm=1536,
        )
        == expected
    )


def test_fa2_decode_splits_skip_ineligible_split_counts():
    # 17 splits cover the same 2 blocks per split as 16 for 32 KV blocks.
    assert (
        _fa2_decode_num_splits(
            num_reqs=2,
            seq_len=4096,
            num_heads_q=16,
            num_heads_kv=1,
            head_dim=128,
            max_splits=32,
            num_sms=34,
            smem_per_sm=102400,
            regs_per_sm=65536,
            max_threads_per_sm=1536,
        )
        == 16
    )
    # 53..58 splits cover the same 5 blocks per split as 52 for 256 KV blocks.
    assert (
        _fa2_decode_num_splits(
            num_reqs=1,
            seq_len=32768,
            num_heads_q=16,
            num_heads_kv=1,
            head_dim=128,
            max_splits=128,
            num_sms=58,
            smem_per_sm=102400,
            regs_per_sm=65536,
            max_threads_per_sm=1536,
        )
        == 52
    )


def test_fa2_decode_splits_defer_when_two_ctas_fit():
    assert (
        _fa2_decode_num_splits(
            num_reqs=1,
            seq_len=8192,
            num_heads_q=16,
            num_heads_kv=4,
            head_dim=128,
            max_splits=32,
            num_sms=132,
            smem_per_sm=233472,
            regs_per_sm=65536,
            max_threads_per_sm=2048,
        )
        == 0
    )


def test_fa2_decode_splits_respect_max_splits():
    kwargs = dict(
        num_reqs=1,
        seq_len=32768,
        num_heads_q=16,
        num_heads_kv=1,
        head_dim=128,
        num_sms=142,
        smem_per_sm=102400,
        regs_per_sm=65536,
        max_threads_per_sm=1536,
    )
    assert _fa2_decode_num_splits(max_splits=16, **kwargs) == 16
    assert _fa2_decode_num_splits(max_splits=32, **kwargs) == 32
    assert _fa2_decode_num_splits(max_splits=128, **kwargs) == 128
    assert _fa2_decode_num_splits(max_splits=1, **kwargs) == 1


def test_fa2_decode_splits_capped_fallback():
    kwargs = dict(
        num_reqs=3,
        seq_len=4096,
        num_heads_q=16,
        num_heads_kv=8,
        head_dim=128,
        num_sms=34,
        smem_per_sm=102400,
        regs_per_sm=65536,
        max_threads_per_sm=1536,
    )
    assert _fa2_decode_num_splits(max_splits=2, **kwargs) == 2
    assert _fa2_decode_num_splits(max_splits=32, **kwargs) == 5
    assert _fa2_num_splits_heuristic(13, 264, 512, 32) == 18
    assert (
        _fa2_decode_num_splits(
            num_reqs=39,
            seq_len=6400,
            num_heads_q=16,
            num_heads_kv=1,
            head_dim=128,
            max_splits=64,
            num_sms=58,
            smem_per_sm=102400,
            regs_per_sm=65536,
            max_threads_per_sm=1536,
        )
        == 8
    )


def _make_builder(
    *,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL,
    max_splits: int = 32,
    num_heads: int = 16,
    num_kv_heads: int = 8,
    max_model_len: int = 4096,
    **attention_kwargs,
) -> tuple[FlashAttentionMetadataBuilder, torch.device]:
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3-0.6B", max_model_len=max_model_len, block_size=64
    )
    if num_kv_heads != vllm_config.model_config.model_arch_config.total_num_kv_heads:
        vllm_config.model_config.model_arch_config = replace(
            vllm_config.model_config.model_arch_config,
            total_num_kv_heads=num_kv_heads,
        )
    vllm_config.attention_config.flash_attn_version = 2
    vllm_config.attention_config.flash_attn_max_num_splits_for_cuda_graph = max_splits
    vllm_config.compilation_config.cudagraph_mode = cudagraph_mode
    vllm_config.compilation_config.max_cudagraph_capture_size = 64
    layer_name = "model.layers.0.self_attn.attn"
    device = torch.device("cuda")

    with set_current_vllm_config(vllm_config):
        layer = Attention(
            num_heads=num_heads,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=num_kv_heads,
            cache_config=vllm_config.cache_config,
            prefix=layer_name,
            attn_backend=FlashAttentionBackend,
            **attention_kwargs,
        )
        vllm_config.compilation_config.static_forward_context[layer_name] = layer
        try:
            builder = FlashAttentionMetadataBuilder(
                create_standard_kv_cache_spec(vllm_config),
                [layer_name],
                vllm_config,
                device,
            )
        finally:
            vllm_config.compilation_config.static_forward_context.pop(layer_name, None)
    return builder, device


def _fake_device_props(
    *,
    num_sms: int,
    smem_per_sm: int,
    regs_per_sm: int,
    max_threads_per_sm: int,
):
    real_props = torch.cuda.get_device_properties(torch.device("cuda"))

    class Props:
        multi_processor_count = num_sms
        shared_memory_per_multiprocessor = smem_per_sm
        regs_per_multiprocessor = regs_per_sm
        max_threads_per_multi_processor = max_threads_per_sm

        def __getattr__(self, name):
            return getattr(real_props, name)

    return Props()


def _patch_sm89_props(monkeypatch) -> None:
    props = _fake_device_props(
        num_sms=34,
        smem_per_sm=102400,
        regs_per_sm=65536,
        max_threads_per_sm=1536,
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *args, **kwargs: props
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fa2_decode_cudagraph_capture_sets_split(monkeypatch):
    builder, device = _make_builder()
    props = torch.cuda.get_device_properties(device)

    for num_reqs in (1, 2, 5):
        common = create_common_attn_metadata(
            BatchSpec([4096] * num_reqs, [1] * num_reqs),
            64,
            device,
            arange_block_indices=True,
        )
        expected = _fa2_decode_num_splits(
            num_reqs=num_reqs,
            seq_len=common.max_seq_len,
            num_heads_q=16,
            num_heads_kv=8,
            head_dim=128,
            max_splits=32,
            num_sms=props.multi_processor_count,
            smem_per_sm=props.shared_memory_per_multiprocessor,
            regs_per_sm=props.regs_per_multiprocessor,
            max_threads_per_sm=props.max_threads_per_multi_processor,
        )
        assert builder.build_for_cudagraph_capture(common).max_num_splits == expected

    assert builder.build(0, common).max_num_splits == 0

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True, raising=False)
    single_req = create_common_attn_metadata(
        BatchSpec([4096], [1]), 64, device, arange_block_indices=True
    )
    batch_invariant = builder.build_for_cudagraph_capture(single_req)
    assert batch_invariant.max_num_splits == 1


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fa2_decode_cudagraph_capture_sets_split_on_sm89(monkeypatch):
    _patch_sm89_props(monkeypatch)
    builder, device = _make_builder()

    for num_reqs, expected in ((1, 4), (2, 2), (5, 3)):
        common = create_common_attn_metadata(
            BatchSpec([4096] * num_reqs, [1] * num_reqs),
            64,
            device,
            arange_block_indices=True,
        )
        metadata = builder.build_for_cudagraph_capture(common)
        assert metadata.max_num_splits == expected

    single_req = create_common_attn_metadata(
        BatchSpec([4096], [1]), 64, device, arange_block_indices=True
    )
    assert builder.build(0, single_req).max_num_splits == 0

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True, raising=False)
    assert builder.build_for_cudagraph_capture(single_req).max_num_splits == 1


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fa2_decode_cudagraph_capture_defers_on_two_cta_gpus(monkeypatch):
    common = create_common_attn_metadata(
        BatchSpec([8192], [1]), 64, torch.device("cuda"), arange_block_indices=True
    )
    _patch_sm89_props(monkeypatch)
    sm89_builder, _ = _make_builder(num_kv_heads=4, max_model_len=8192)
    assert sm89_builder.build_for_cudagraph_capture(common).max_num_splits == 8

    two_cta_props = _fake_device_props(
        num_sms=132,
        smem_per_sm=233472,
        regs_per_sm=65536,
        max_threads_per_sm=2048,
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *args, **kwargs: two_cta_props
    )
    two_cta_builder, _ = _make_builder(num_kv_heads=4, max_model_len=8192)
    assert two_cta_builder.build_for_cudagraph_capture(common).max_num_splits == 0


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fa2_decode_cudagraph_capture_respects_max_splits(monkeypatch):
    _patch_sm89_props(monkeypatch)
    builder, device = _make_builder(max_splits=2)
    common = create_common_attn_metadata(
        BatchSpec([4096], [1]), 64, device, arange_block_indices=True
    )
    assert builder.build_for_cudagraph_capture(common).max_num_splits == 2
    assert builder.build(0, common).max_num_splits == 0


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fa2_decode_cudagraph_capture_requires_single_token_decode(monkeypatch):
    _patch_sm89_props(monkeypatch)
    builder, device = _make_builder()
    multi_token = create_common_attn_metadata(
        BatchSpec([1024, 1024], [2, 2]), 64, device, arange_block_indices=True
    )
    assert builder.build_for_cudagraph_capture(multi_token).max_num_splits == 0


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "builder_kwargs",
    [
        {"per_layer_sliding_window": 128},
        {"logits_soft_cap": 30.0},
        {"alibi_slopes": [0.1] * 16},
        {"num_heads": 8, "num_kv_heads": 8},
    ],
)
def test_fa2_decode_cudagraph_capture_skips_ineligible_layers(
    monkeypatch, builder_kwargs
):
    _patch_sm89_props(monkeypatch)
    builder, device = _make_builder(**builder_kwargs)
    common = create_common_attn_metadata(
        BatchSpec([4096], [1]), 64, device, arange_block_indices=True
    )
    assert builder.build_for_cudagraph_capture(common).max_num_splits == 0


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fa2_decode_cudagraph_capture_skips_piecewise(monkeypatch):
    _patch_sm89_props(monkeypatch)
    builder, device = _make_builder(cudagraph_mode=CUDAGraphMode.PIECEWISE)
    common = create_common_attn_metadata(
        BatchSpec([4096], [1]), 64, device, arange_block_indices=True
    )
    assert builder.build_for_cudagraph_capture(common).max_num_splits == 0
    assert builder.build(0, common).max_num_splits == 0
