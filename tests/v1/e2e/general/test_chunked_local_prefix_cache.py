# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import Llama4ForCausalLM, Llama4TextConfig

from tests.models.utils import check_logprobs_close
from vllm import SamplingParams, TokensPrompt, envs
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Mixed FP8 KV-cache layer test requires CUDA",
)
def test_chunked_local_prefix_cache_with_mixed_kv_dtypes(
    vllm_runner, tmp_path, monkeypatch
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    config = Llama4TextConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        intermediate_size_mlp=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=256,
        attention_chunk_size=64,
        no_rope_layers=[1, 0],
        interleave_moe_layer_step=100,
        num_local_experts=2,
        use_qk_norm=False,
        initializer_range=0.08,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        model = Llama4ForCausalLM(config)
        model.save_pretrained(tmp_path)
        del model

    with vllm_runner(
        str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float16",
        enforce_eager=True,
        compilation_config={"mode": 0},
        attention_config={"backend": "TRITON_ATTN"},
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=1,
        block_size=16,
        num_gpu_blocks_override=64,
        kv_cache_memory_bytes=16 << 20,
        enable_prefix_caching=True,
        disable_hybrid_kv_cache_manager=False,
        kv_cache_dtype="fp8",
        kv_cache_dtype_skip_layers=["0"],
    ) as runner:
        llm = runner.get_llm()
        scheduler = llm.llm_engine.engine_core.engine_core.scheduler
        assert sorted(
            (group.manager_cls.__name__, group.block_size)
            for group in scheduler.kv_cache_config.kv_cache_groups
        ) == [
            ("ChunkedLocalAttentionManager", 16),
            ("FullAttentionManager", 32),
        ]

        tokens = [3 + (i * 37) % 500 for i in range(113)]
        prompt = TokensPrompt(prompt_token_ids=tokens)
        params = SamplingParams(
            temperature=0,
            max_tokens=1,
            logprobs=5,
            ignore_eos=True,
            detokenize=False,
        )
        cold = llm.generate(prompt, params, use_tqdm=False)[0]
        warm = llm.generate(prompt, params, use_tqdm=False)[0]
        assert warm.num_cached_tokens == 96
        check_logprobs_close(
            outputs_0_lst=[
                (list(cold.outputs[0].token_ids), "", cold.outputs[0].logprobs)
            ],
            outputs_1_lst=[
                (list(warm.outputs[0].token_ids), "", warm.outputs[0].logprobs)
            ],
            name_0="cold",
            name_1="prefix hit",
            always_check_logprobs=True,
        )
