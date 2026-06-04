# Part 1.3 — Benchmark Analysis

## 1. Setup

- **Hardware:** Apple M2, 8 cores (8 physical / 8 logical), macOS
- **MPI:** Open MPI 5.0.9, `world_size = 4`
- **Stack:** Python 3.x, NumPy 1.26.4, mpi4py, dtype float64
- **Each cell** = avg ms / forward pass over 20 iters (after a warm-up), `topk=2`
- **Threading:** BLAS pinned to one thread per rank
  (`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1`)
  when launching the benchmark. Without this, every rank's NumPy/Accelerate
  spins up its own thread pool, the 4 ranks oversubscribe the 8 cores against
  each other, and timings blow up non-monotonically (`SimpleMoE` alone jumped to
  ~15 s at hidden=1024). Pinning one BLAS thread per rank gives MPI a clean
  4-way split and the trends below.

Run with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  mpirun --oversubscribe -n 4 python benchmark.py
```

## 2. Sweeps

**Sweep A — batch size** (feature_dim=32, hidden=256):

| batch | SimpleMoE | MoE_TP | MoE_EP |
|------:|----------:|-------:|-------:|
|     8 |      0.31 |   0.45 |   0.24 |
|    32 |      1.01 |   0.48 |   0.46 |
|   128 |      3.62 |   1.10 |   1.19 |
|   512 |     15.15 |   6.81 |   4.30 |

**Sweep B — hidden dim** (batch=64, feature_dim=32):

| hidden | SimpleMoE | MoE_TP | MoE_EP |
|-------:|----------:|-------:|-------:|
|     64 |      1.14 |   0.64 |   0.57 |
|    256 |      1.76 |   0.72 |   0.69 |
|   1024 |      4.13 |   1.65 |   0.83 |
|   4096 |     18.31 |   7.51 |   2.81 |

## 3. Discussion

**Small workloads (batch=8).** `SimpleMoE` (0.31 ms) actually beats `MoE_TP`
(0.45 ms) and is on par with `MoE_EP` (0.24 ms). The matmul is tiny, so
wall-clock time is dominated by the fixed per-collective latency of the MPI
primitives — TP fires ~2 `Allgather`s per used expert, EP fires two `alltoall`s
plus one `allreduce` per forward. With so little arithmetic to amortize, both
parallel variants are **communication-/latency-bound**, and TP (the most
collectives) is the slowest.

**Large batch (batch=512).** Once the work is large enough to amortize the
collectives, splitting it pays off: EP (4.30 ms) < TP (6.81 ms) < Simple
(15.15 ms). EP wins because its all-to-all payload is just the routed token
vectors (proportional to `batch * feature_dim`) and each rank runs its one
expert only on the tokens routed to it, i.e. roughly `1/world_size` of the work.

**Large hidden (hidden=4096).** This is where the two diverge most: EP 2.81 ms
vs TP 7.51 ms vs Simple 18.31 ms. The reason is *what each collective moves*:

- **TP -> `Allgather`.** Each rank holds a column shard of every expert,
  computes the full batch through its shard, then `Allgather`s the partial
  columns to rebuild the full activation. The gathered payload for `fc1` scales
  with the hidden dimension (proportional to `batch * hidden`). So as hidden
  grows, TP's communication grows alongside its compute — it stays *partly
  communication-bound* and only reaches ~2.4x over Simple on this axis.
- **EP -> `alltoall`.** Each rank owns one whole expert. The all-to-all ships
  token vectors (size proportional to `batch * feature_dim`) — **independent of
  `hidden`**. When hidden blows up, EP's communication is unchanged while its
  per-rank expert matmul (proportional to `batch * feature * hidden`) is
  parallelized `world_size`-ways. EP becomes **compute-bound** and scales almost
  linearly with the work, giving the ~6.5x edge over Simple at hidden=4096.

**Takeaway.** TP is the right tool when a single expert is too big to fit on one
rank — it shards the weight matrix — but it pays an `Allgather` whose volume
tracks the hidden dimension. EP keeps each expert intact and only moves tokens,
so its communication is decoupled from expert size, making it the better choice
for wide experts. EP's caveat is load imbalance: if routing is skewed, the rank
owning a hot expert does disproportionate work. For tiny inputs, neither beats
the serial reference — the collective latency dominates.