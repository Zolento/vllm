# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark FA2 paged decode split counts under CUDA graphs.

Mirrors the Qwen3-0.6B packed KV-cache geometry and the full CUDA graph
semantics where `max_seqlen_k` is fixed to `max_model_len` while
`seqused_k` varies at replay.
"""

import argparse
import statistics

import torch
from tabulate import tabulate

from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.attention.backends.flash_attn import _fa2_decode_num_splits
from vllm.vllm_flash_attn.flash_attn_interface import (
    fa_version_unsupported_reason,
    flash_attn_varlen_func,
    is_fa_version_supported,
)


def _make_packed_kv_cache(
    num_blocks: int,
    num_kv_heads: int,
    block_size: int,
    head_dim: int,
    dtype: torch.dtype,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    # vLLM stores packed KV as [num_blocks, num_kv_heads, block_size, 2 * D].
    packed = torch.randn(
        num_blocks,
        num_kv_heads,
        block_size,
        2 * head_dim,
        dtype=dtype,
        device=device,
    )
    return packed.transpose(1, 2).split(head_dim, dim=-1)


def _make_call(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    scale: float,
    num_splits: int,
):
    def run() -> None:
        flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            max_seqlen_q=1,
            max_seqlen_k=max_model_len,
            softmax_scale=scale,
            causal=True,
            block_table=block_table,
            num_splits=num_splits,
            fa_version=2,
        )

    return run


def _capture_graph(run) -> torch.cuda.CUDAGraph:
    run()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph


def _time_graphs(
    graphs: dict[str, torch.cuda.CUDAGraph],
    trials: int,
    replays: int,
) -> dict[str, list[float]]:
    for graph in graphs.values():
        for _ in range(50):
            graph.replay()
    torch.accelerator.synchronize()

    times: dict[str, list[float]] = {name: [] for name in graphs}
    arms = list(graphs)
    for trial in range(trials):
        order = arms if trial % 2 == 0 else arms[::-1]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            torch.accelerator.synchronize()
            times[name].append(start.elapsed_time(end) * 1000.0 / replays)
    return times


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not is_fa_version_supported(2):
        raise RuntimeError(f"FA2 unsupported: {fa_version_unsupported_reason(2)}")

    device = "cuda"
    props = torch.cuda.get_device_properties(device)
    print(
        f"GPU={props.name} SMs={props.multi_processor_count} "
        f"smem/SM={props.shared_memory_per_multiprocessor} "
        f"torch={torch.__version__} cuda={torch.version.cuda}"
    )

    max_blocks_per_seq = (args.max_model_len + args.block_size - 1) // args.block_size
    num_blocks = max(args.batches) * max_blocks_per_seq
    k, v = _make_packed_kv_cache(
        num_blocks,
        args.num_kv_heads,
        args.block_size,
        args.head_dim,
        torch.bfloat16,
        device,
    )
    scale = args.head_dim**-0.5

    rows = []
    for batch in args.batches:
        num_splits = _fa2_decode_num_splits(
            num_reqs=batch,
            seq_len=args.max_model_len,
            num_heads_q=args.num_q_heads,
            num_heads_kv=args.num_kv_heads,
            head_dim=args.head_dim,
            max_splits=args.max_splits,
            num_sms=props.multi_processor_count,
            smem_per_sm=props.shared_memory_per_multiprocessor,
            regs_per_sm=props.regs_per_multiprocessor,
            max_threads_per_sm=props.max_threads_per_multi_processor,
        )
        if num_splits <= 1:
            print(f"batch={batch}: selected {num_splits} split(s), skipping")
            continue

        for context in args.contexts:
            if context > args.max_model_len:
                continue
            block_table = (
                torch.arange(max_blocks_per_seq, dtype=torch.int32, device=device)[
                    None, :
                ]
                + torch.arange(batch, dtype=torch.int32, device=device)[:, None]
                * max_blocks_per_seq
            ).contiguous()
            q = torch.randn(
                batch,
                args.num_q_heads,
                args.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
            seqused_k = torch.full((batch,), context, dtype=torch.int32, device=device)

            outputs = {}
            graphs = {}
            for name, splits in (("auto", 0), ("selected", num_splits)):
                out = torch.empty_like(q)
                graphs[name] = _capture_graph(
                    _make_call(
                        q,
                        k,
                        v,
                        out,
                        cu_seqlens_q,
                        seqused_k,
                        block_table,
                        args.max_model_len,
                        scale,
                        splits,
                    )
                )
                out.fill_(float("nan"))
                outputs[name] = out
            for graph in graphs.values():
                graph.replay()
            torch.accelerator.synchronize()
            max_diff = (
                (outputs["selected"].float() - outputs["auto"].float()).abs().max()
            )
            assert max_diff.item() < 2e-2, f"batch={batch} ctx={context}: {max_diff}"

            times = _time_graphs(graphs, args.trials, args.replays)
            auto_us = statistics.median(times["auto"])
            selected_us = statistics.median(times["selected"])
            rows.append(
                {
                    "batch": batch,
                    "context": context,
                    "auto_us": round(auto_us, 2),
                    "selected_splits": num_splits,
                    "selected_us": round(selected_us, 2),
                    "speedup": round(auto_us / selected_us, 3),
                    "max_diff": f"{max_diff.item():.6f}",
                }
            )

    if not rows:
        print("No eligible batches for this device configuration.")
        return

    print(
        tabulate(
            rows,
            headers="keys",
            floatfmt=(".0f", ".0f", ".2f", ".0f", ".2f", ".3f", ".6f"),
        )
    )


if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description="Benchmark FA2 paged decode split counts under CUDA graphs."
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument(
        "--contexts", type=int, nargs="+", default=[512, 1024, 2048, 4096]
    )
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-splits", type=int, default=32)
    parser.add_argument("--num-q-heads", type=int, default=16)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--replays", type=int, default=200)
    main(parser.parse_args())
