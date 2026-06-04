"""Model training cost analysis for Part 2."""
import argparse
import json
import math


def _load(path):
    with open(path) as f:
        return json.load(f)


def model_training_cost_analysis_llama(model_config_path):
    cfg = _load(model_config_path)

    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]
    V = cfg["vocab_size"]
    n_h = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    S = cfg["max_position_embeddings"]            # grading convention: seq = max_pos
    head_dim = H // n_h
    tied = cfg.get("tie_word_embeddings", False)

    # ---------- (1) parameters ----------
    # each linear of (in,out) holds in*out weights; Llama uses no biases.
    embed = V * H
    lm_head = 0 if tied else V * H                # tie_word_embeddings = false here

    # GQA: Q keeps n_h heads, K/V only n_kv heads, O maps back to H.
    q = H * (n_h * head_dim)
    k = H * (n_kv * head_dim)
    v = H * (n_kv * head_dim)
    o = (n_h * head_dim) * H
    attn = q + k + v + o

    mlp = 3 * H * I                               # SwiGLU = gate + up + down
    norm = 2 * H                                  # input_ln + post_attn_ln

    per_layer = attn + mlp + norm
    total_params = embed + lm_head + L * per_layer + H   # + final rmsnorm

    # ---------- (2) forward FLOPs of ONE layer (batch=1, 1 MAC = 2 FLOPs) ----------
    # a linear costs 2*S*(in*out) = 2*S*(its param count).
    f_proj = 2 * S * attn
    # QK^T and probs@V: each 2 * n_h * S^2 * head_dim = 2*S^2*H  (n_h*head_dim = H)
    f_attn = 2 * (2 * S * S * H)
    f_mlp = 2 * S * mlp                           # = 6*S*H*I
    flops_layer = f_proj + f_attn + f_mlp
    flops_layer_TF = flops_layer / 1e12

    # ---------- (3) peak forward memory of ONE layer, bf16, remat ----------
    # remat at layer boundaries => only this layer's weights + its own forward
    # activations are live. forward-only: no gradients, no optimizer states.
    b = 2                                         # bf16 = 2 bytes
    w = per_layer * b
    act_sh = S * H * b                            # one [S,H] buffer
    act_scores = n_h * S * S * b                  # materialized [n_h,S,S] softmax (dominates)
    act_mlp_mid = 2 * S * I * b                   # gate & up coexist before down
    attn_phase = act_scores + 3 * act_sh          # residual + q/k/v-ish + attn out
    mlp_phase = act_mlp_mid + act_sh
    peak = w + max(attn_phase, mlp_phase)
    peak_memory_GB = peak / 1e9

    return total_params, flops_layer_TF, peak_memory_GB


def model_training_cost_analysis_deepseek(model_config_path):
    cfg = _load(model_config_path)

    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]
    V = cfg["vocab_size"]
    n_h = cfg["num_attention_heads"]
    S = cfg["max_position_embeddings"]
    tied = cfg.get("tie_word_embeddings", False)

    q_lora = cfg["q_lora_rank"]
    kv_lora = cfg["kv_lora_rank"]
    qk_nope = cfg["qk_nope_head_dim"]
    qk_rope = cfg["qk_rope_head_dim"]
    v_head = cfg["v_head_dim"]

    n_routed = cfg["n_routed_experts"]
    n_shared = cfg["n_shared_experts"]
    topk = cfg["num_experts_per_tok"]
    moe_I = cfg["moe_intermediate_size"]
    k_dense = cfg["first_k_dense_replace"]

    # ---------- MLA attention params (per layer) ----------
    q_head = qk_nope + qk_rope                    # per-head q/k width = 192
    mla = 0
    mla += H * q_lora                             # q down-proj
    mla += q_lora * (n_h * q_head)                # q up-proj
    mla += H * (kv_lora + qk_rope)                # kv down-proj (+ decoupled rope key)
    mla += kv_lora * (n_h * (qk_nope + v_head))   # kv up-proj (k_nope + value)
    mla += (n_h * v_head) * H                     # o-proj
    mla += q_lora + kv_lora                       # q_a / kv_a layernorms

    def mlp_dense(inter):                         # gate + up + down
        return 3 * H * inter

    dense_mlp = mlp_dense(I)
    moe_full = n_routed * mlp_dense(moe_I) + n_shared * mlp_dense(moe_I) + H * n_routed
    moe_act = topk * mlp_dense(moe_I) + n_shared * mlp_dense(moe_I) + H * n_routed
    norm = 2 * H

    dense_layer = mla + dense_mlp + norm
    moe_layer = mla + moe_full + norm
    moe_layer_act = mla + moe_act + norm

    embed = V * H
    lm_head = 0 if tied else V * H
    n_moe = L - k_dense                           # first_k_dense_replace dense, rest MoE

    total_params = (embed + lm_head + H
                    + k_dense * dense_layer + n_moe * moe_layer)
    activated_params = (embed + lm_head + H
                        + k_dense * dense_layer + n_moe * moe_layer_act)
    model_training_cost_analysis_deepseek.activated_params = activated_params

    # ---------- FLOPs of one MoE layer (batch=1, MAC=2) ----------
    # only activated linears run per token; MLA sets the attention dims.
    act_linear = (mla - (q_lora + kv_lora)) + moe_act   # exclude tiny norms
    f_proj = 2 * S * act_linear
    f_qk = 2 * n_h * S * S * q_head
    f_av = 2 * n_h * S * S * v_head
    flops_layer_TF = (f_proj + f_qk + f_av) / 1e12

    # ---------- peak memory of one MoE layer, bf16 ----------
    # all 256 experts must be resident; flash-style attention (S=163840 makes
    # the [n_h,S,S] matrix ~PB, so it is never materialized).
    b = 2
    w = moe_layer * b
    act_sh = S * H * b
    act_expert_mid = 2 * S * moe_I * b
    peak_memory_GB = (w + 3 * act_sh + act_expert_mid) / 1e9

    return total_params, flops_layer_TF, peak_memory_GB


# GPU table: price $/h (spot, assumed), peak fp16/bf16 FLOPs/s; MFU = 40%.
_GPUS = {"H100": (3.0, 989e12), "H200": (4.0, 989e12), "B200": (6.0, 2250e12)}
_MFU = 0.40


def get_optimal_N_D_from_cost(cost_budget):
    # (1) effective FLOPs each GPU buys, (2) pick the max.
    def eff_flops(price, peak):
        gpu_hours = cost_budget / price
        return peak * _MFU * gpu_hours * 3600.0

    best_gpu, training_budget_flops = None, -1.0
    for name, (price, peak) in _GPUS.items():
        f = eff_flops(price, peak)
        if f > training_budget_flops:
            best_gpu, training_budget_flops = name, f

    # (3) minimize L(N,D) = 406.4/N^0.34 + 410.7/D^0.29 + 1.69  s.t.  6ND = F.
    # sub D = F/(6N) and ternary-search over log N (the objective is convex).
    A, a, B, b = 406.4, 0.34, 410.7, 0.29
    F = training_budget_flops

    def loss(N):
        D = F / (6.0 * N)
        return A * N ** (-a) + B * D ** (-b) + 1.69

    lo, hi = math.log(1e6), math.log(1e13)
    for _ in range(200):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if loss(math.exp(m1)) < loss(math.exp(m2)):
            hi = m2
        else:
            lo = m1
    N = math.exp((lo + hi) / 2)
    D = F / (6.0 * N)
    return N, D, training_budget_flops, best_gpu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model training cost analysis")
    parser.add_argument("--model_config", type=str)
    parser.add_argument("--training_budget", type=float, default=None)
    args = parser.parse_args()

    if args.model_config:
        if "deepseek" in args.model_config:
            num_parameters, num_flops, memory_cost = (
                model_training_cost_analysis_deepseek(args.model_config))
            print(f"Activated parameters/token: "
                  f"{model_training_cost_analysis_deepseek.activated_params}")
        elif "llama" in args.model_config:
            num_parameters, num_flops, memory_cost = (
                model_training_cost_analysis_llama(args.model_config))
        else:
            print("Unknown model type — name your config llama*.json or deepseek*.json")
            raise SystemExit(1)
        print(f"Number of parameters: {num_parameters}")
        print(f"Number of TFLOPs: {num_flops}")
        print(f"Peak memory cost: {memory_cost} GBs")

    if args.training_budget:
        N, D, training_budget_flops, best_gpu = get_optimal_N_D_from_cost(
            args.training_budget)
        print(f"best_gpu: {best_gpu}")
        print(f"training_budget_flops: {training_budget_flops}")
        print(f"Optimal N: {N}")
        print(f"Optimal D: {D}")
