# Week 7 Tue (extra): What Changed in vLLM Speculative Decoding Since Lecture 22

Lecture 22 (mid-2024) and the vLLM benchmark post (October 2024) describe the V0 engine. This note covers what changed since, from official vLLM sources only, and marks what is in **vLLM 0.21.0** (released 2026-05-15), the version my Modal launcher pins.

Sources:

- [Speculative Decoding](https://docs.vllm.ai/en/v0.21.0/features/speculative_decoding/) and [Draft Models](https://docs.vllm.ai/en/v0.21.0/features/speculative_decoding/draft_model/), vLLM 0.21.0 docs
- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm), 2025-09-05, speculative decoding section
- [Speculators v0.3.0: speculative decoding training support](https://vllm.ai/blog/2025-12-13-speculators-v030), 2025-12-13
- [P-EAGLE: Parallel Speculative Decoding in vLLM](https://vllm.ai/blog/2026-03-13-p-eagle), 2026-03-13
- [Parallel All the Way Down: Beyond Single-Token Generation](https://vllm.ai/blog/2026-07-28-speculators-parallel-drafting), 2026-07-28
- [Adaptive Verification in vLLM: DSpark confidence-scheduled verification](https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification), 2026-08-14
- [Exploring Speculative Decoding in vLLM on AMD GPUs](https://vllm.ai/blog/2026-08-23-speculative-decoding-amd-gpus), 2026-08-23
- [Adaptive Verification Without a Confidence Head](https://vllm.ai/blog/2026-10-14-adaptive-verification-online-estimator), 2026-10-14
- The [#speculative-decoding tag](https://vllm.ai/blog/tags/speculative-decoding) on the vLLM blog lists 25 posts; the ones above cover the engine and the methods. The rest are mostly day-0 model launches that ship a speculator.

## Main Idea

Three things changed. The engine was rewritten (V1) with a simpler speculation path. The proposers got much better and are now trained per target model, with parallel drafting removing the cost of drafting many tokens. And the 2024 promise of **dynamic speculation**, verifying less when the GPU is busy, arrived in August 2026 as **adaptive verification**, after 0.21. So on 0.21, the high-QPS slowdown from the 2024 post should still be there to measure.

## 1. Timeline

| When | Change | In 0.21? |
|---|---|---|
| Mid-2024 | Lecture 22: V0 framework, propose, score, verify; draft model and n-gram; not yet fast in open source | Replaced |
| Oct 2024 | vLLM post: up to 2.8x at QPS 1, up to 1.8x slower at high QPS; dynamic speculation "on the roadmap" | |
| By Sep 2025 | V1 engine: speculation built into the model runner; n-gram, EAGLE, Medusa; **separate draft models not supported yet** | |
| Dec 2025 | Speculators v0.3.0: train your own EAGLE-3 drafter for a target model | Yes |
| Mar 2026 | P-EAGLE: all draft tokens in one forward pass (`parallel_drafting`), from v0.16.0 | Yes |
| Mar 2026 | Hidden-state extraction from vLLM, used to train speculators | Predates 0.21 |
| By May 2026 | Separate draft models back: the 0.21 docs example is **Qwen3-8B with a Qwen3-0.6B draft** | Yes |
| 2026-05-15 | **vLLM 0.21.0 released**: methods `draft_model`, `ngram`, `suffix`, `mtp`, `eagle3`, `dflash`, PARD, MLP | Pinned |
| May 2026 | EAGLE 3.1 (more robust EAGLE 3, compatible with EAGLE 3 checkpoints); Speculators v0.5.0 (DFlash, online training) | After |
| Jul 2026 | P-EAGLE, DFlash and DSpark parallel drafters supported in Speculators and vLLM | Partly (DSpark after) |
| Aug 2026 | **Adaptive verification** with DSpark's confidence head | After |
| Oct 2026 | Adaptive verification for **any** draft-model speculator, via an online acceptance estimator | After |

## 2. The V1 Engine Path

From the Anatomy post. There is no separate speculative worker any more; the model runner does it:

1. At startup, create a `drafter` (e.g. `NgramProposer`) and a `rejection_sampler` (partly written in Triton), and load draft weights if any.
2. Run the normal prefill with the target model.
3. After sampling, call `propose_draft_token_ids(k)` and store the result in `request.spec_token_ids`.
4. Next step, the scheduler counts those k tokens as new tokens, so `allocate_slots` reserves **KV cache blocks** for them.
5. Run one target forward pass over context plus draft tokens.
6. The rejection sampler accepts left to right instead of normal sampling.

The rejection rule, spelled out:

- If the target's probability for the draft token is at least the draft's, accept it.
- Otherwise accept it with probability `p_target / p_draft`.
- Stop at the first rejection and sample that position from the rebalanced distribution `max(p_target - p_draft, 0)`, normalized.
- If all k are accepted, sample one more token from the target for free: the **bonus token** from the lecture.

Configuration also changed. The old flat flags (`--speculative-model`, `--num-speculative-tokens`) are deprecated; everything goes in one `--speculative-config` JSON object.

## 3. Better Proposers

The lecture's menu was a draft model or n-gram. The field moved to drafters **trained against one specific target**, using the target's hidden states:

| Proposer | Idea | Source numbers |
|---|---|---|
| **EAGLE-3** | A light draft network fed the target's hidden states; drafts autoregressively | Speculators: 1.5 to 3x lower latency |
| **MTP** | Prediction heads built into the target model itself | Gemma 4 26B MTP on GSM8K: 2.74x (8x MI300X) |
| **P-EAGLE** | EAGLE drafter that emits all k tokens in **one** forward pass | GPT-OSS-20B on one B200: 1.55 to 1.69x over EAGLE-3 at concurrency 1, falling to 1.05 to 1.25x at concurrency 64 |
| **DFlash** | Block-diffusion drafter: predicts a whole block in parallel, feeding target features into the drafter's KV cache | Gemma 4 26B on MATH500: 2.87x (8x MI300X) |
| **DSpark** | Parallel drafter plus causal correction and a **confidence head** per drafted token | Shipped with several late-2026 day-0 launches (Mistral Large 4, Kimi K3, ERNIE 5.5 Flash) |

Why parallel drafting matters: an autoregressive drafter costs k forward passes for k tokens, so drafting cost grows with speculation length and drafters had to stay tiny. Parallel drafting makes that cost flat, which allows larger drafters and longer drafts.

The P-EAGLE numbers show the 2024 lesson still holds for new methods: the gain is largest at concurrency 1 and shrinks as load rises.

### Training your own drafter: Speculators

The [Speculators](https://github.com/vllm-project/speculators) library (Red Hat AI) answers the old problem that matching draft models were hard to find:

- It captures the target's hidden states during prefill, from three intermediate layers, using a vLLM worker extension.
- It trains an EAGLE-3 drafter offline with "train-time testing", which simulates multi-step drafting during training.
- It saves a checkpoint with a `speculators_config`, so `vllm serve` picks the drafter up directly.

Pretrained speculators exist for Qwen3, including two for my target:

- `RedHatAI/Qwen3-8B-speculator.eagle3`
- `RedHatAI/Qwen3-8B-speculator.peagle`

Example from the Speculators post:

```bash
vllm serve RedHatAI/Qwen3-8B-FP8-dynamic \
  --speculative-config '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 5, "method": "eagle3"}'
```

## 4. The 2024 Promise Kept: Adaptive Verification

The 2024 post said vLLM would shorten speculation when load is high. That arrived in 2026 as **adaptive verification**, after 0.21.

**The problem, in numbers:** acceptance decays by position. In a 7-token DSpark block, the first drafted token survives verification over 70% of the time and the last under 10%. At concurrency 1 the GPU has idle compute, so those weak late tokens are nearly free. At concurrency 256 the GPU is saturated and rejected tokens take compute from real ones, so throughput drops. **No fixed `num_speculative_tokens` is best across all loads.**

**The fix:**

1. Score how likely each drafted token is to survive. DSpark's confidence head does this (August 2026).
2. Multiply along each request to get survival probabilities.
3. Each step, pick a global verification budget B across all requests, the top B tokens by survival, to maximize expected tokens per unit of step time, using a profiled cost table.

Low concurrency then behaves like a long fixed block and high concurrency like a short one. In the August post's sweep from concurrency 1 to 256 (DeepSeek-V4-Pro on 8x B300), it stayed on the throughput-versus-interactivity frontier throughout.

The October 2026 follow-up removed the need for a trained confidence head. A small logistic regression maps the drafter's own top-token confidence to acceptance probability, refitted continuously from live accept and reject decisions. So **any** draft-model speculator, including a plain small model, can use it. It is enabled with `"enable_adaptive_verification": true` in the speculative config.

## 5. The Lecture's Open Items, Two Years On

| Lecture 22 said | Status |
|---|---|
| Not yet fast in open source; do not deploy yet | Production default: 2026 model launches ship with a speculator (MTP, EAGLE-3, DFlash, DSpark) |
| Draft model and n-gram are the proposers | Trained drafters (EAGLE-3, MTP, DFlash, DSpark) lead; draft model and n-gram remain |
| Proposer and target must share a tokenizer | Still true for draft models. Speculators builds target-to-draft vocabulary mappings for its drafters |
| Drafting is sequential, so drafters must be tiny | Parallel drafting (P-EAGLE, DFlash, DSpark) drafts k tokens in one pass |
| Lossless rejection sampling only; lossy options planned | 0.21 exposes `rejection_sample_method`: `strict`, `probabilistic`, `synthetic`; later versions add more (`block`, `draft_sample_method`) |
| Speculation may never help at large batch sizes | Mostly true with a fixed length; adaptive verification is the answer, after 0.21 |
| Dynamic speculation planned (2024 post) | Done as adaptive verification, August and October 2026 |
| Top-1 only; tree speculation needs a mask kernel | Not covered by the sources I read |

## Key Points to Retain

- The core math has not changed: draft, verify in one pass, rejection sample, bonus token. What changed is where the drafts come from and how many get verified.
- Acceptance decays with position, so the last speculative tokens are the cheapest to drop. That is why fixed-length speculation hurts at high load.
- vLLM 0.21 has the `eagle3` method but **not** adaptive verification. My crossover measurement is therefore the raw fixed-length behaviour the curriculum asks for.
- **Wednesday uses the EAGLE-3 speculator, not a plain draft model.** `RedHatAI/Qwen3-8B-speculator.eagle3` was trained for `Qwen/Qwen3-8B`, the exact BF16 checkpoint I serve. Its model card adds three constraints:
  - It was trained on ShareGPT and UltraChat, so benchmarking on ShareGPT would overstate acceptance. I will use **MT-Bench** instead and say why in the write-up.
  - It was trained with Qwen3's thinking mode off, so requests go to `/v1/chat/completions` with thinking disabled.
  - The card recommends `num_speculative_tokens: 3` and reports 2.1 to 2.5 accepted tokens per step at k=3 on an A100 (summaries 2.13, coding 2.39, maths 2.48). It names vLLM 0.11; I need to confirm it loads on 0.21.
- The 0.21 metrics design page does not list the speculative decoding metric names. Read them from a live server's `/metrics` endpoint on Wednesday rather than guessing.
