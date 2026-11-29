# Week 7 Mon: vLLM Speculative Decoding Docs

Source: [Speculative Decoding](https://docs.vllm.ai/en/v0.21.0/features/speculative_decoding/), vLLM docs. Read at v0.21.0, the version my Modal launcher pins; the curriculum links `latest`.

## Main Idea

Speculative decoding lowers **inter-token latency** for **medium-to-low QPS, memory-bound** workloads. A cheap proposer guesses several tokens, the target model checks them in one forward pass, and every accepted guess is a token that did not cost a full decode step. The docs are a method menu plus a config schema; the method-selection table is the part to keep.

## 1. Methods in vLLM 0.21

Model-based methods give the largest latency cuts. Model-free methods give smaller ones but add little work at peak traffic.

| Method | `method` value | Needs |
|---|---|---|
| EAGLE | `eagle3` | An EAGLE head trained for the target model |
| Multi-Token Prediction (MTP) | `mtp` | A target model with native MTP layers |
| Draft model | `draft_model` | A separate small model with the **same vocabulary** |
| Parallel Draft Model (PARD) | | A PARD-trained draft model |
| MLP speculator | | A compatible MLP speculator |
| N-gram (prompt lookup) | `ngram` | Nothing; matches spans in the prompt |
| Suffix decoding | `suffix` | Nothing; a suffix tree over prompts and past outputs |

`dflash` also appears as a `method` value in the schema.

## 2. Method Selection at a Glance

The docs' own table. It is qualitative: real gains depend on model family, traffic, hardware and sampling.

| Method | Low QPS (latency) | High QPS (throughput) | Notes |
|---|---|---|---|
| EAGLE | High gain | Medium to high gain | Strong general-purpose model-based method |
| MTP | High gain | Medium to high gain | Best when the target has native MTP |
| Draft model | High gain | **Medium gain** | Needs a separate draft model |
| Parallel Draft Model | High gain | Medium to high gain | Low draft latency |
| MLP speculator | Medium to high gain | Medium gain | When a compatible speculator exists |
| N-gram | Low to medium gain | Medium gain | Lightweight, easy to enable |
| Suffix decoding | Low to medium gain | Medium gain | Dynamic speculation depth |

Every row shrinks or holds from low to high QPS; none grows. That is the crossover the Wednesday build is meant to find.

## 3. Configuration

One JSON object on `vllm serve`:

```bash
vllm serve <target-model> \
  --speculative-config '{
    "method": "draft_model",
    "model": "<draft-model>",
    "num_speculative_tokens": 5
  }'
```

| Key | Meaning |
|---|---|
| `method` | `draft_model`, `ngram`, `suffix`, `mtp`, `eagle3`, `dflash`; inferred when omitted if possible |
| `model` | Draft model, EAGLE head or auxiliary model; often omitted for `ngram`, `suffix`, `mtp` |
| `num_speculative_tokens` | Tokens proposed per step (k) |
| `draft_tensor_parallel_size` | Tensor parallelism for the draft; `tensor_parallel_size` is **not** valid here |
| `max_model_len` | Draft model context length |
| `parallel_drafting` | Parallel draft token generation; EAGLE and draft-model only |
| `rejection_sample_method` | `strict` (default), `probabilistic`, or `synthetic` |
| `synthetic_acceptance_rate` | Target acceptance rate for `synthetic`; useful to test the system at a fixed acceptance |

N-gram adds `prompt_lookup_min` and `prompt_lookup_max` (both default 5). Suffix decoding adds tree depth, cache size, a speculation-length cap and a minimum token probability.

Sampling settings such as `temperature` stay request parameters, not speculative-config keys.

## 4. Is the Output the Same?

Three levels of guarantee:

1. **Theoretical:** speculative sampling is lossless up to hardware numerics (Chen et al. 2023).
2. **Algorithmic:** vLLM tests that its rejection sampler converges to the target distribution, and that **greedy decoding with speculation matches greedy decoding without it**.
3. **Logprobs are not guaranteed stable** across runs, so outputs can still differ slightly. Batch size changes and floating-point non-determinism are the named causes.

## 5. Limits

- Draft models are not supported in `vllm<=0.10.0`. My 0.21.0 is fine.
- Pipeline parallelism did not compose with speculative decoding as of `vllm<=0.15.0`. Not relevant on one GPU.
- For reproducible measurements the docs point at `spec_decode_offline.py` and the benchmark CLI.

## Key Points to Retain

- Speculative decoding is a latency tool for memory-bound decode. At high QPS the GPU is compute-bound and the extra proposal and verification work costs more than it saves.
- A draft model must share the target's vocabulary. Wednesday uses an EAGLE-3 speculator trained for Qwen3-8B instead (`"method": "eagle3"`), which sidesteps the problem; see [what changed since 2024](week7-spec-decode-since-2024.md).
- `num_speculative_tokens` is the main knob: more proposals win more when acceptance is high and waste more compute when it is low.
- Greedy speculation must reproduce greedy output exactly. That is a cheap correctness check to run before any timing.
- For Wednesday: the docs promise "high gain" at low QPS and only "medium gain" at high QPS for draft models. My job is to find the request rate on an L40S where that gain reaches zero, and report it even if it is low.
