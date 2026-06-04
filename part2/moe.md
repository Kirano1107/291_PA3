# Part 2.3 — Why MoE?

I compare a dense **Llama-3 8B** (8.03B params, all active per token) against
**DeepSeek-V3**, which my analysis puts at **671B total / 37.6B activated** per
token (top-8 of 256 routed experts + 1 shared, on 58 MoE layers; the first 3
layers stay dense).

## 1. Total vs. activated parameters -> FLOPs and memory

A dense model's training FLOPs scale with *all* its weights: `C ~= 6*N*D`. An
MoE only routes each token through `topk` experts, so its **compute** scales
with the *activated* count, not the total. DeepSeek-V3 does roughly the
per-token FLOPs of a ~37B dense model while holding ~671B params -- an ~18x
capacity-to-compute ratio. The catch is **memory**: all 671B weights must be
resident (every expert can be hit by *some* token in a batch), so a single MoE
layer's weight footprint (~23 GB in bf16, vs ~0.4 GB for a Llama-3 layer)
dwarfs its activations. MoE trades cheap FLOPs for expensive parameter memory.

## 2. Communication cost (TP/EP collectives, all-to-all)

Expert parallelism shards experts across ranks, so every MoE layer needs **two
all-to-all** exchanges per forward pass: dispatch tokens to the rank owning
their expert, then combine results back. All-to-all volume grows with
`batch * topk * hidden` and with the number of ranks experts are spread over;
raising `num_experts` spreads experts thinner (more ranks to reach) and raising
`topk` multiplies the dispatched token volume directly. A dense model only pays
all-reduce on TP shards, whose volume is independent of expert count. So MoE
turns extra capacity into **network traffic**, and all-to-all is latency-bound
and bandwidth-sensitive in a way dense all-reduce is not.

## 3. Inference economics: cheap at low load, costly when imbalanced

At low load (few tokens) the active-FLOPs advantage is real: you serve a token
for ~37B-worth of compute while wielding 671B of knowledge. But routing is
data-dependent. Under high load, **token-bucket imbalance** and **hot experts**
(a few popular experts receiving far more than the average `N*topk/E` tokens)
leave most GPUs idle while the hot ones become the bottleneck, and capacity
limits force token dropping or padding. Effective utilization (MFU) drops, and
the per-token cost can exceed a dense model whose work is perfectly balanced by
construction.

## 4. One advantage and one disadvantage at the same training budget

- **Advantage -- capacity per FLOP.** For a fixed `6ND` budget, an MoE buys far
  more parameters (knowledge) per training FLOP than a dense model, because
  only `topk/E` of the experts fire per token. DeepSeek-V3 reaches frontier
  quality at ~37B activated FLOPs/token -- compute a dense model of that
  quality could not match.
- **Disadvantage -- memory and routing overhead.** That capacity is dead weight
  that must be stored, sharded, and shuffled. The all-to-all communication,
  load-balancing/aux losses needed to keep experts from collapsing, and idle
  capacity under skewed load mean an MoE is harder to train stably and to serve
  efficiently than a same-budget dense baseline.
