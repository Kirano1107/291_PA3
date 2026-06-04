# PA3 Part 3: Speculative Decoding

**Target model:** `EleutherAI/pythia-1.4b-deduped`
**Draft model:** `EleutherAI/pythia-160m-deduped`
**Hardware:** NVIDIA GeForce RTX 5060 (8 GB), CUDA 12.8
**Precision:** fp16, greedy decoding, batch size 1

---

## 3.1 Implementation

The decoder follows the single-sequence formulation. Each round opens with the draft
model generating `k` tokens greedily from the current context, after which the prompt
prefix is sliced away so that only the newly proposed tokens remain. The target model
then evaluates the whole proposal in one forward pass over the concatenated sequence of
length `L + k`. Because the logit at position `i` predicts the token at position `i + 1`,
the target's judgment on the `j`-th draft token is read from position `L - 1 + j`, and
position `L - 1 + k` supplies the bonus token that the target would emit if no rejection
occurred. Taking the argmax across these `k + 1` positions produces the verification
targets.

Acceptance proceeds up to the first position where the target's argmax disagrees with
the draft. One target token is always appended afterward, serving either as the
correction at the point of rejection or as the bonus token when the entire proposal is
confirmed. Since this token is committed regardless of outcome, every round advances the
sequence by at least one position and the loop is guaranteed to make progress.

The two initialization routines load each model in half precision on the GPU and switch
them to evaluation mode with key-value caching active. The GPT-NeoX tokenizer carries no
dedicated padding token, so the end-of-sequence token is reused for padding to keep
batched tokenization well defined.

---

## 3.2 Performance (>=1.0x speedup, >=75% acceptance)

All timings below discard one warmup decode and then average over three runs at
`max_tokens = 100` with `num_speculative_tokens = 8` under greedy decoding. The first
prompt was re-measured after warmup, since its initial reading was distorted by GPU
startup cost.

| Prompt | Speculative (s) | Baseline (s) | Speedup | Acceptance |
|--------|----------------:|-------------:|--------:|-----------:|
| "The future of artificial intelligence is" | 1.12 | 1.48 | 1.32x | 91.67% |
| "Write a short story about a robot…" | 1.02 | 1.46 | 1.43x | 100.00% |
| "Write the lyrics to the song…" | 1.09 | 1.38 | 1.27x | 93.75% |

The speculative decoder outran the autoregressive baseline on every prompt, with
speedups ranging from 1.27 to 1.43 times and a mean close to 1.34. Acceptance remained
high across all three cases, from 91.67 percent up to full agreement. The advantage
traces back to how the target model spends memory bandwidth. Decoding a single token on
this GPU is limited by the time needed to stream model weights rather than by arithmetic,
so verifying `k + 1` tokens in one pass spreads a single weight read across several
committed tokens. The robot prompt produced complete draft-target agreement under greedy
decoding, which explains why it yielded the strongest speedup of the set.

---

## 3.3 Analysis and Evaluation

### Sweep over num_speculative_tokens

| k  | Acceptance rate | Speedup |
|---:|----------------:|--------:|
| 2  | 97.06%          | 1.26x   |
| 4  | 95.24%          | 1.54x   |
| 8  | 91.67%          | 1.32x   |
| 16 | 85.71%          | 1.41x   |

Acceptance declines steadily as `k` increases, dropping from 97.06 percent at `k = 2` to
85.71 percent at `k = 16`. The behavior reflects compounding error: each speculative
token beyond the first depends on draft tokens that may already have diverged from the
target, so one early disagreement discards the remainder of that round's proposal.
Speedup does not move in the same orderly fashion. It reaches a maximum of 1.54 times at
`k = 4` before settling into a noisier band near 1.3 to 1.4 times at the larger settings.
A small `k` commits only a few tokens per verification pass and leaves the batched
evaluation underused, while a large `k` spends draft computation on tokens that are
frequently rejected. The readings at `k = 8` and `k = 16` also carry more timing noise
than the summary figures imply, because each run generates roughly 100 tokens in about
one second and per-run latency at `k = 8` varied between 0.91 and 1.35 seconds. On this
hardware `k = 4` stands out as the most favorable operating point, though its margin over
the neighboring settings is slim.

### Optimizations and their effect

Discarding a warmup decode had the largest single effect on the reported numbers. The
first call into the GPU pays for kernel compilation and the initial upload of weights
into device memory, which roughly doubled that call's latency (about 0.54 seconds while
cold against roughly 1.1 seconds once warm). Without this step the first prompt measured
0.86 times, an artifact of the speculative path absorbing startup cost while the baseline
ran on an already warm device.

Half precision contributed by reducing the volume of weight data transferred per step,
which is the quantity that governs latency in this bandwidth-limited regime. Greedy
verification, apart from satisfying the assignment specification, made the acceptance
criterion deterministic, and the identical acceptance rate across repeated runs of a
given prompt confirms that. One direction left unexplored is reuse of the target
key-value cache between rounds. The present loop recomputes attention over the full
context of length `L + k` on each iteration, so caching the verified prefix would remove
that redundant work.

---

## Bonus 3.B: N-gram lookup decoding with draft-model fallback

The bonus variant draws its speculative proposals from the running sequence rather than
the draft model whenever it can. At each step it takes the most recent n-gram, up to
length three, searches the earlier text for the same pattern, and copies the tokens that
followed its most recent prior occurrence. The draft model is consulted only when no such
match exists. A lookup of this form costs a few array comparisons instead of a forward
pass, so any round it serves removes the draft model from the critical path.

The implementation reuses the loaded target and draft models, the tokenizer, and the
verifier from Part 3.1, replacing only the proposal step. It therefore adds no GPU memory
and inherits the single-pass verification already validated above. Timings average three
runs after one warmup, at `max_tokens = 100` and `num_speculative_tokens = 8`.

| Prompt | Method | Time (s) | Acceptance | n-gram hit rate | Speedup |
|--------|--------|---------:|-----------:|----------------:|--------:|
| AI prompt | baseline | 1.54 | n/a | n/a | 1.00x |
| AI prompt | draft-spec | 0.90 | n/a | n/a | 1.71x |
| AI prompt | ngram-spec | 0.32 | 91.7% | 83.3% | 4.82x |
| Happy Birthday | baseline | 1.38 | n/a | n/a | 1.00x |
| Happy Birthday | draft-spec | 0.88 | n/a | n/a | 1.57x |
| Happy Birthday | ngram-spec | 0.25 | 93.8% | 91.7% | 5.61x |

**Why the acceptance rate changes.** The shift comes from where the proposals originate.
The draft model predicts the next tokens from a learned distribution that approximates the
target, whereas the lookup proposes a verbatim segment the model has already produced. The
lookup turned out to match often on both prompts, with hit rates of 83.3 percent on the
open-ended prompt and 91.7 percent on the repetitive one. A 1.4 billion parameter model
tends to reuse phrasing and sentence shapes even in free continuation, which gives the
suffix n-gram frequent earlier occurrences to copy from, so the open-ended case was not as
unfavorable to the method as expected. Acceptance held near the draft-model level (91.7 and
93.8 percent), because the copied tokens are close to what the target would generate.

Most of the speedup comes from cost rather than acceptance. On a matched round the proposal
is assembled by array lookup, so the draft model's eight-step forward pass is skipped
entirely and the round reduces to a single target verification pass. The draft-model
decoder pays that draft cost on every round, which is why the n-gram variant reached 4.82
and 5.61 times against 1.71 and 1.57 times for draft speculation. When the running text
holds nothing worth copying the variant falls back to the draft model, so its behavior is
bounded below by the base decoder rather than degraded by the lookup.
