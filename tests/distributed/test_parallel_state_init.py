# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from pathlib import Path

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.parallel import ParallelConfig
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    get_inner_dp_world_group,
    init_distributed_environment,
)


def _init_external_launcher_worker(rank: int, init_method: str) -> None:
    parallel_config = ParallelConfig(
        distributed_executor_backend="external_launcher",
        nnodes=2,
        tensor_parallel_size=2,
        data_parallel_size=1,
    )
    vllm_config = VllmConfig(parallel_config=parallel_config)
    try:
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(
                world_size=2,
                rank=rank,
                local_rank=0,
                backend="gloo",
                distributed_init_method=init_method,
            )
            inner_dp_world = get_inner_dp_world_group()
            assert inner_dp_world.world_size == 2
    finally:
        destroy_distributed_environment()


def _init_external_launcher_dp_worker(rank: int, init_method: str) -> None:
    os.environ["RANK"] = str(rank)
    parallel_config = ParallelConfig(
        distributed_executor_backend="external_launcher",
        nnodes=4,
        tensor_parallel_size=2,
        data_parallel_size=2,
        data_parallel_size_local=1,
    )
    vllm_config = VllmConfig(parallel_config=parallel_config)
    try:
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(
                world_size=4,
                rank=rank,
                local_rank=0,
                backend="gloo",
                distributed_init_method=init_method,
            )
            inner_dp_world = get_inner_dp_world_group()
            expected_ranks = [0, 1] if rank < 2 else [2, 3]
            assert inner_dp_world.ranks == expected_ranks
            assert inner_dp_world.world_size == 2
    finally:
        destroy_distributed_environment()


@pytest.mark.timeout(60)
def test_external_launcher_multinode_initializes_inner_dp_group(tmp_path: Path):
    store_path = tmp_path / "store"
    torch.multiprocessing.spawn(
        _init_external_launcher_worker,
        args=(f"file://{store_path}",),
        nprocs=2,
        join=True,
    )


@pytest.mark.timeout(90)
def test_external_launcher_multinode_dp_initializes_inner_dp_groups(tmp_path: Path):
    store_path = tmp_path / "store"
    torch.multiprocessing.spawn(
        _init_external_launcher_dp_worker,
        args=(f"file://{store_path}",),
        nprocs=4,
        join=True,
    )
