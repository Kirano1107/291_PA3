"""Benchmark harness for Part 1.3.

Sweeps two axes ({batch_size}, {hidden_dim}) and prints a timing table
(ms / forward pass) for SimpleMoE, MoE_TP, and MoE_EP so the numbers can be
dropped straight into analysis.md.

Run with (from the `pa3/` directory, same convention as `test_moe.py`):
    mpirun --oversubscribe -n 4 python part1/benchmark.py
"""
import time

import numpy as np

from mpi_wrapper import mpi
from rng import get_rng
from moe import SimpleMoE, MoE_EP, MoE_TP


def run_moe(moe_type, batch_size=8, feature_dim=32, hidden_dim=128,
            output_dim=64, num_experts=None, topk=2, n_iters=20):
    if num_experts is None:
        num_experts = mpi.Get_size()

    if mpi.Get_rank() == 0:
        X = get_rng().randn(batch_size, feature_dim)
    else:
        X = None
    X = mpi.bcast(X, root=0)

    model_cls = {"simple": SimpleMoE, "ep": MoE_EP, "tp": MoE_TP}[moe_type]
    moe = model_cls(
        input_dim=feature_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_experts=num_experts,
        topk=topk,
    )

    _ = moe(X)  # warm up
    mpi.Barrier()

    t0 = time.time()
    for _ in range(n_iters):
        outputs = moe(X)
    mpi.Barrier()
    avg_ms = 1000 * (time.time() - t0) / n_iters

    return outputs, avg_ms


def _row(tag, **kwargs):
    """Time all three variants for one config and print a table row."""
    _, t_simple = run_moe("simple", **kwargs)
    _, t_tp = run_moe("tp", **kwargs)
    _, t_ep = run_moe("ep", **kwargs)
    if mpi.Get_rank() == 0:
        print(f"{tag:18}  {t_simple:>11.3f}  {t_tp:>11.3f}  {t_ep:>11.3f}")


def _header(title):
    if mpi.Get_rank() == 0:
        print(f"\n# {title}")
        print(f"{'config':18}  {'simple(ms)':>11}  {'tp(ms)':>11}  {'ep(ms)':>11}")


def benchmark_moe():
    ws = mpi.Get_size()
    # feature_dim / hidden_dim / output_dim must be divisible by ws so that
    # ShardedLinear can column-shard them. Derive feat from ws to stay valid
    # for any `mpirun -n <N>`.
    feat = 8 * ws

    if mpi.Get_rank() == 0:
        print(f"world_size = {ws}")

    # Sweep A — batch size (fixed hidden=256, topk=2).
    _header(f"Sweep A: batch size  (feature_dim={feat}, hidden=256, topk=2)")
    for b in (8, 32, 128, 512):
        _row(f"batch={b}", batch_size=b, feature_dim=feat,
             hidden_dim=256, output_dim=feat, topk=2)

    # Sweep B — hidden dim (fixed batch=64, topk=2).
    _header(f"Sweep B: hidden dim  (batch=64, feature_dim={feat}, topk=2)")
    for h in (64, 256, 1024, 4096):
        _row(f"hidden={h}", batch_size=64, feature_dim=feat,
             hidden_dim=h, output_dim=feat, topk=2)


if __name__ == "__main__":
    benchmark_moe()