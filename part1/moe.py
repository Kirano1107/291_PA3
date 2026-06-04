"""Mixture-of-Experts: reference, tensor-parallel, and expert-parallel variants.

You will implement `ShardedLinear`, `MoE_TP`, and `MoE_EP` in this file. The
reference `SimpleMoE` and a pre-built `Router` are provided.
"""
import os

import numpy as np
from mpi4py import MPI

from mpi_wrapper import mpi
from rng import get_rng, rng_context


class Linear:
    """Simple linear layer y = xW + b."""

    def __init__(self, in_features, out_features):
        self.weight = get_rng().randn(in_features, out_features) * 0.01
        self.bias = np.zeros(out_features)

    def __call__(self, x):
        return np.dot(x, self.weight) + self.bias


class Expert:
    """Two-layer MLP expert with ReLU."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        with rng_context("expert"):
            self.fc1 = Linear(input_dim, hidden_dim)
            self.fc2 = Linear(hidden_dim, output_dim)

    def __call__(self, x):
        hidden = self.fc1(x)
        hidden = np.maximum(0, hidden)  # ReLU
        return self.fc2(hidden)


class Router:
    """Softmax-gated top-k router (replicated across ranks)."""

    def __init__(self, input_dim, num_experts):
        self.linear = Linear(input_dim, num_experts)

    def __call__(self, x, topk=1):
        logits = self.linear(x)
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        indices = np.argsort(-probs, axis=1)[:, :topk]
        gates = np.take_along_axis(probs, indices, axis=1)
        gates = gates / np.sum(gates, axis=1, keepdims=True)
        return indices, gates


# ---------------------------------------------------------------------------
# Reference implementation: not parallel. Use this to verify correctness.
# ---------------------------------------------------------------------------
class SimpleMoE:
    def __init__(self, input_dim, hidden_dim, output_dim, num_experts, topk=1):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        self.topk = min(topk, num_experts)

        with rng_context("router"):
            self.router = Router(input_dim, num_experts)

        with rng_context("expert"):
            self.experts = [
                Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)
            ]

    def forward(self, x):
        batch_size = x.shape[0]
        indices, gates = self.router(x, self.topk)
        outputs = np.zeros((batch_size, self.output_dim))
        for k in range(self.topk):
            for i in range(batch_size):
                expert_idx = indices[i, k]
                gate = gates[i, k]
                item = x[i : i + 1]
                expert_output = self.experts[expert_idx](item)
                outputs[i] += gate * expert_output[0]
        return outputs

    def __call__(self, x):
        return self.forward(x)


# ---------------------------------------------------------------------------
# Part 1.1 — Tensor Parallel MoE.
# ---------------------------------------------------------------------------
class ShardedLinear:
    """Linear layer whose weight is column-sharded across MPI ranks.

    Each rank stores a `(in_features, out_features // world_size)` slice of the
    weight matrix. The forward pass produces the *full* output of shape
    `(batch, out_features)` on every rank, which means a collective is required
    to reassemble the columns each rank computed.

    Requires that `out_features` is evenly divisible by the world size.
    """

    def __init__(self, in_features, out_features):
        self.rank = mpi.Get_rank()
        self.world_size = mpi.Get_size()

        assert out_features % self.world_size == 0, (
            f"Output features ({out_features}) must be evenly divisible by "
            f"world size ({self.world_size})"
        )

        self.in_features = in_features
        self.out_features_global = out_features
        self.local_out_features = out_features // self.world_size
        self.output_offset = self.rank * self.local_out_features

        # Initialize local weights and bias
        self.weight = get_rng().randn(in_features, self.local_out_features) * 0.01
        self.bias = get_rng().randn(self.local_out_features)

    def __call__(self, x):
        if x.shape[0] == 0:
            return np.zeros((0, self.out_features_global), dtype=np.float32)

        # This rank only holds a column slice of W, so it can only compute the
        # columns [output_offset : output_offset + local_out_features].
        local = np.dot(x, self.weight) + self.bias  # (batch, local_out_features)

        # Reassemble the full output. allgather hands back one slice per rank in
        # rank order, and rank r owns columns starting at r*local_out_features,
        # so concatenating along the column axis rebuilds the full
        # (batch, out_features) result identically on every rank.
        shards = mpi.allgather(local)
        result = np.concatenate(shards, axis=1)
        return result


class ShardedExpert:
    """Expert whose weights are sharded along the hidden / output dim."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        with rng_context("expert"):
            self.fc1 = ShardedLinear(input_dim, hidden_dim)
            self.fc2 = ShardedLinear(hidden_dim, output_dim)

    def __call__(self, x):
        hidden = self.fc1(x)
        hidden = np.maximum(0, hidden)
        return self.fc2(hidden)


class MoE_TP:
    """Mixture-of-Experts with tensor-parallel experts.

    Every rank holds a slice of every expert. Routing is replicated. After
    each expert's forward pass, ranks need a collective to reassemble the
    full output of that expert before applying the gate.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_experts, topk=1):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        self.topk = min(topk, num_experts)
        self.rank = mpi.Get_rank()
        self.world_size = mpi.Get_size()

        with rng_context("router"):
            self.router = Router(input_dim, num_experts)

        with rng_context("expert"):
            self.experts = [
                ShardedExpert(input_dim, hidden_dim, output_dim)
                for _ in range(num_experts)
            ]

        if self.rank == 0:
            print(
                f"[MoE_TP] world_size={self.world_size}, num_experts={num_experts}, topk={self.topk}"
            )

    def forward(self, x):
        """
        Args:
            x: `(batch_size, input_dim)` — replicated on every rank.

        Returns:
            `(batch_size, output_dim)` — replicated on every rank.
        """
        batch_size = x.shape[0]
        outputs = np.zeros((batch_size, self.output_dim))

        # 1. Routing is replicated (same router weights + same x on every rank),
        #    so indices/gates are identical everywhere.
        indices, gates = self.router(x, self.topk)

        # 2. Group tokens by the expert they were routed to. Because the
        #    grouping is identical on every rank, all ranks call the experts in
        #    the same order, so the Allgather inside each ShardedLinear lines up
        #    across ranks (no deadlock). Grouping also means each used expert
        #    runs ONE batched forward instead of one call per token, which keeps
        #    the collective count at ~ (#used experts) * 2 per forward instead
        #    of batch * topk * 2.
        for e in range(self.num_experts):
            picked = indices == e                     # (batch, topk) bool
            token_ids, slot_ids = np.where(picked)
            if token_ids.size == 0:
                continue
            tok = x[token_ids]                         # (n_e, input_dim)
            y = self.experts[e](tok)                   # (n_e, output_dim) full
            g = gates[token_ids, slot_ids][:, None]    # (n_e, 1)
            np.add.at(outputs, token_ids, g * y)       # gate-combine

        return outputs

    def __call__(self, x):
        return self.forward(x)


# ---------------------------------------------------------------------------
# Part 1.2 — Expert Parallel MoE.
# ---------------------------------------------------------------------------
class MoE_EP:
    """Mixture-of-Experts with expert-parallel experts.

    Each rank owns *exactly one* expert. After routing, tokens that have been
    assigned to expert `e` must be sent to the rank that owns expert `e`. The
    expert computes its forward pass on the tokens it received and the results
    are sent back to the originating ranks.

    The natural collective for this pattern is **all-to-all**: each rank
    builds `world_size` buckets (one per destination rank) and exchanges them.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_experts, topk=1):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts  # == world size
        self.topk = min(topk, self.num_experts)
        self.rank = mpi.Get_rank()
        self.world_size = mpi.Get_size()

        assert num_experts == self.world_size, (
            "MoE_EP assumes one expert per rank; got "
            f"num_experts={num_experts}, world_size={self.world_size}"
        )

        with rng_context("router"):
            self.router = Router(input_dim, self.num_experts)

        # Each rank initializes its own expert independently — we want the
        # experts to be different, so this rng is rank-specific.
        with rng_context("expert_with_rank"):
            self.expert = Expert(input_dim, hidden_dim, output_dim)

    def forward(self, x):
        """
        Args:
            x: `(batch_size, input_dim)` — replicated on every rank.

        Returns:
            `(batch_size, output_dim)` — replicated on every rank.
        """
        # Bonus path: route the all-to-all through my own PA2 implementation.
        # Off by default so the graded path is the robust pickle-based one.
        if os.environ.get("MOE_EP_MY_ALLTOALL") == "1":
            return self._forward_my_alltoall(x)
        return self._forward_pickle(x)

    def _forward_pickle(self, x):
        """Required EP forward using the variable-size pickle all-to-all."""
        batch_size = x.shape[0]
        ws = self.world_size
        rank = self.rank

        indices, gates = self.router(x, self.topk)

        # The input is replicated, so partition the batch and make each rank
        # responsible for a disjoint set of tokens. Otherwise every rank would
        # redundantly process the whole batch. Rank r owns r, r+ws, r+2ws, ...
        my_tokens = range(rank, batch_size, ws)

        # Bucket my tokens by destination = the expert (== rank) they routed to.
        send = [[] for _ in range(ws)]
        for i in my_tokens:
            for k in range(self.topk):
                e = int(indices[i, k])
                send[e].append((i, float(gates[i, k]), x[i]))

        # Ship tokens to the rank that owns their expert.
        # recv[src] = the bucket that rank `src` sent to me.
        recv = mpi.alltoall(send)

        # Run THIS rank's single expert on everything it received, in one
        # batched forward, and tag each result with where it came from.
        flat = [(src, tid, g, v)
                for src in range(ws) for (tid, g, v) in recv[src]]
        back_send = [[] for _ in range(ws)]
        if flat:
            mat = np.stack([v for (_, _, _, v) in flat])   # (M, input_dim)
            ys = self.expert(mat)                          # (M, output_dim)
            for j, (src, tid, g, _) in enumerate(flat):
                back_send[src].append((tid, g * ys[j]))    # apply the gate

        # Ship the gated results back to the ranks that owned the tokens.
        # back[e] = results that expert e computed for my tokens.
        back = mpi.alltoall(back_send)

        # I only filled the rows for my own tokens; sum across ranks so every
        # rank ends up with the full, replicated output.
        local_out = np.zeros((batch_size, self.output_dim))
        for e in range(ws):
            for (tid, gy) in back[e]:
                local_out[tid] += gy
        return mpi.allreduce(local_out)

    def _forward_my_alltoall(self, x):
        """Bonus (README 1.2): EP exchange via my PA2 buffered all-to-all.

        `mpi.myAlltoall` is a fixed equal-segment NumPy all-to-all, so it can't
        take variable-size buckets directly. We zero-pad every
        (rank -> expert) bucket up to a common capacity C and pack the metadata
        (origin token id + gate) into the same buffer so a single myAlltoall
        moves tokens and bookkeeping together.
        """
        batch_size = x.shape[0]
        ws = self.world_size
        rank = self.rank
        feat = self.input_dim
        out = self.output_dim

        indices, gates = self.router(x, self.topk)
        my_tokens = range(rank, batch_size, ws)

        buckets = [[] for _ in range(ws)]
        for i in my_tokens:
            for k in range(self.topk):
                e = int(indices[i, k])
                buckets[e].append((i, float(gates[i, k]), x[i]))

        # Common capacity = max bucket size over ALL ranks and destinations.
        local_cap = max((len(b) for b in buckets), default=0)
        C = max(int(mpi.allreduce(local_cap, op=MPI.MAX)), 1)

        # Pack: send[e, j] = [token_vec(feat), token_id, gate]. Padded rows are
        # marked with token_id = -1 so the receiver drops them.
        send = np.zeros((ws, C, feat + 2), dtype=np.float64)
        send[:, :, feat] = -1.0
        for e in range(ws):
            for j, (tid, g, v) in enumerate(buckets[e]):
                send[e, j, :feat] = v
                send[e, j, feat] = tid
                send[e, j, feat + 1] = g

        recv = np.empty_like(send)
        mpi.myAlltoall(send, recv)          # recv[src] = slab from rank `src`

        # Run my expert on every valid received row; write the gated result back
        # into the same (src, slot) position so it routes home unchanged.
        ret = np.zeros((ws, C, out + 1), dtype=np.float64)
        ret[:, :, 0] = -1.0
        for src in range(ws):
            for j in range(C):
                tid = recv[src, j, feat]
                if tid < 0:                 # padding
                    continue
                g = recv[src, j, feat + 1]
                v = recv[src, j, :feat]
                ret[src, j, 0] = tid
                ret[src, j, 1:] = g * self.expert(v[None, :])[0]

        back = np.empty_like(ret)
        mpi.myAlltoall(ret, back)           # back[e] = results from expert e

        local_out = np.zeros((batch_size, out), dtype=np.float64)
        for e in range(ws):
            for j in range(C):
                tid = back[e, j, 0]
                if tid < 0:
                    continue
                local_out[int(round(tid))] += back[e, j, 1:]
        return mpi.allreduce(local_out)

    def __call__(self, x):
        return self.forward(x)