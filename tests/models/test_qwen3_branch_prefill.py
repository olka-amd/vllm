# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random

import torch

from vllm.model_executor.models.qwen3_branch_prefill import _branch_allowed, _layout


def test_branch_prefill_positions_and_mask():
    """Branch b's tokens sit at fork_b, fork_b + 1, ... and see committed[:fork_b]
    and their branch so far; committed tokens stay causal."""
    rng = random.Random(0)
    for _ in range(100):
        committed = rng.randint(2, 40)
        branches = [
            [rng.randint(1, committed), rng.randint(1, 5)]
            for _ in range(rng.randint(1, 6))
        ]
        n = committed + sum(length for _, length in branches)
        positions, fork_of, branch_of = _layout(n, branches)

        expected = torch.ones(n, n, dtype=torch.bool).tril()
        start = committed
        for fork, length in branches:
            end = start + length
            assert positions[start:end].tolist() == list(range(fork, fork + length))
            for q in range(start, end):
                expected[q] = False
                expected[q, :fork] = True
                expected[q, start : q + 1] = True
            start = end

        q, kv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        allowed = _branch_allowed(
            torch.from_numpy(fork_of).long(), torch.from_numpy(branch_of).long(), q, kv
        )
        assert torch.equal(allowed & (kv <= q), expected)
