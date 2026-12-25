# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
)


@pytest.mark.parametrize(
    "num_reqs,seq_len,num_heads_kv,head_dim,expected",
    [
        (1, 4096, 8, 128, 4),
        (2, 4096, 8, 128, 2),
        (4, 4096, 8, 128, 0),
        (3, 4096, 8, 128, 0),
        (1, 4096, 4, 128, 8),
        (2, 4096, 4, 128, 4),
        (1, 4096, 1, 128, 32),
        (2, 4096, 1, 128, 17),
        (1, 128, 8, 128, 0),
        (1, 4096, 8, 256, 4),
        (1, 4096, 8, 32, 0),
    ],
)
def test_fa2_decode_splits_fill_one_sm89_wave(
    num_reqs, seq_len, num_heads_kv, head_dim, expected
):
    assert (
        _fa2_decode_num_splits(
            num_reqs=num_reqs,
            seq_len=seq_len,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            num_sms=34,
            smem_per_sm=102400,
            regs_per_sm=65536,
            max_threads_per_sm=1536,
        )
        == expected
    )


def test_fa2_decode_splits_defer_when_two_ctas_fit():
    assert (
        _fa2_decode_num_splits(
            num_reqs=1,
            seq_len=4096,
            num_heads_kv=8,
            head_dim=128,
            num_sms=132,
            smem_per_sm=233472,
            regs_per_sm=65536,
            max_threads_per_sm=2048,
        )
        == 0
    )


def test_fa2_decode_splits_capped_at_fa2_limit():
    assert (
        _fa2_decode_num_splits(
            num_reqs=1,
            seq_len=32768,
            num_heads_kv=1,
            head_dim=128,
            num_sms=142,
            smem_per_sm=102400,
            regs_per_sm=65536,
            max_threads_per_sm=1536,
        )
        == 128
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fa2_decode_cudagraph_capture_sets_wave_split(monkeypatch):
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3-0.6B", max_model_len=4096, block_size=64
    )
    vllm_config.attention_config.flash_attn_version = 2
    vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    vllm_config.compilation_config.max_cudagraph_capture_size = 64
    layer_name = "model.layers.0.self_attn.attn"
    device = torch.device("cuda")

    with set_current_vllm_config(vllm_config):
        layer = Attention(
            num_heads=16,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=8,
            cache_config=vllm_config.cache_config,
            prefix=layer_name,
            attn_backend=FlashAttentionBackend,
        )
        vllm_config.compilation_config.static_forward_context[layer_name] = layer
        try:
            builder = FlashAttentionMetadataBuilder(
                create_standard_kv_cache_spec(vllm_config),
                [layer_name],
                vllm_config,
                device,
            )
            props = torch.cuda.get_device_properties(device)
        finally:
            vllm_config.compilation_config.static_forward_context.pop(layer_name, None)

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
                num_heads_kv=8,
                head_dim=128,
                num_sms=props.multi_processor_count,
                smem_per_sm=props.shared_memory_per_multiprocessor,
                regs_per_sm=props.regs_per_multiprocessor,
                max_threads_per_sm=props.max_threads_per_multi_processor,
            )
            metadata = builder.build_for_cudagraph_capture(common)
            assert metadata.max_num_splits == expected

        eager_metadata = builder.build(0, common)
        assert eager_metadata.max_num_splits == 0

        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True, raising=False)
        single_req = create_common_attn_metadata(
            BatchSpec([4096], [1]), 64, device, arange_block_indices=True
        )
        batch_invariant_metadata = builder.build_for_cudagraph_capture(single_req)
        assert batch_invariant_metadata.max_num_splits == 1
