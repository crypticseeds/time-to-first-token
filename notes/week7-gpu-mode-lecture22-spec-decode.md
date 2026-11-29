# Week 7 Tue: GPU MODE Lecture 22, Hacker's Guide to Speculative Decoding in vLLM

Source: [Lecture 22: Hacker's Guide to Speculative Decoding in vLLM](https://www.youtube.com/watch?v=9wNAgpX6z_4) (Cade Daniel, Anyscale, hosted by Mark Saroufim). First half, about 35 of 69 minutes, read from the auto-generated transcript.

The talk is from mid-2024 and walks through vLLM's original (V0) engine: `SpecDecodeWorker`, `MultiStepWorker`, `NGramWorker`. vLLM 0.21, which I run, uses the V1 engine, so the class and file names no longer match. The propose, score, verify structure is what carries over.

## Main Idea

Speculative decoding amortizes the cost of loading the model's weights over several tokens. vLLM implements it as one framework with three swappable stages: **propose**, **score**, **verify**. Whether it helps comes down to three numbers: how long proposing takes, how often proposals are accepted, and how long verification takes.

## 1. Why It Works: Two Observations

1. **Decode is often memory-bound.** In live, latency-sensitive serving, most of each step is spent moving weights from HBM to SRAM, not computing. Speculation spends extra FLOPs, so it only pays when FLOPs are idle.
2. **Not every token needs the whole model.** Words like "the", "is", whitespace and `return` are easy to predict. A 70B model is overkill for them.

So: propose likely tokens cheaply, get the target's probabilities for all of them in one pass, accept or reject. Every accepted token reuses one weight load.

The memory hierarchy Cade used (from the FlashAttention paper), to make "memory-bound" concrete:

| Level | Capacity | Bandwidth |
|---|---|---|
| CPU DRAM | ~1 TB or more | ~13 GB/s (as cited) |
| GPU HBM (A100 class) | 40 to 80 GB | ~1.5 TB/s |
| GPU SRAM | ~20 to 40 MB | ~20 TB/s |

"Loading the model" each step means HBM to SRAM. The L40S I use has 864 GB/s of memory bandwidth.

When asked whether speculation helps at large batch sizes, Cade said it is an open research question and he believed it never will, though he had not validated that.

## 2. How to Estimate the Speedup

```text
inter-token latency = step time / tokens accepted per step
```

| | Step time | Tokens per step | Latency per token |
|---|---:|---:|---:|
| No speculation | 30 ms | 1.0 | 30 ms |
| With speculation | 40 ms (propose + score + verify overhead) | 2.5 | 16 ms |

Almost 2x, even though each step got a third slower. The three things to track:

1. **Proposal time.** A transformer draft is accurate but costs GPU time; n-gram is CPU-only and nearly free but much less accurate.
2. **Alignment** between proposer and target on your data.
3. **Verification time** plus framework overhead.

### Measuring alignment

- vLLM records the **draft acceptance rate**: of every proposed token, the share the target accepted. It is empirical, not a KL divergence, but a good proxy for how well the draft fits **your** workload.
- **System efficiency** = tokens actually emitted per step / the maximum possible (k accepted + 1 bonus token). For example 2.5 / 3.0.
- The **bonus token**: when every proposal is accepted, the target's verification pass already produced the next token, so one extra comes free.

Rule of thumb from Anyscale's production deployment (December 2023): **3 speculative tokens** per sequence, about **50% lower inter-token latency** at small batch sizes. Llama 2 7B at batch size about 5 went from **26 ms to 12 ms** per token at temperature 1, an ideal case with simple prompts.

## 3. Is It Lossless?

Yes, with **rejection sampling** (Leviathan et al.; Chen et al., DeepMind): the output distribution equals the target model's, up to floating-point limits. His merged test showed draft and target distributions that differed a lot still produced output matching the target after rejection sampling.

Constraint: sampling parameters (temperature, penalties) must be applied to **both** the draft and target distributions in the same way.

**Lossy** verifiers (e.g. Medusa's typical acceptance) accept more tokens and trade some quality for speed.

## 4. The Framework: Propose, Score, Verify

| Stage | Input | Output |
|---|---|---|
| **Propose** | The sequence so far | k speculative tokens + their probabilities under the proposer |
| **Score** | The sequence + speculative tokens | Probabilities of those tokens under the **target** |
| **Verify** | Token IDs, proposer probabilities, target probabilities | Accepted tokens |

In V0 this was a **speculative decode worker** that met the same interface as a normal GPU worker. Its `execute_model` decided per step whether to speculate, then ran: get proposals, score them, verify them, convert to CPU tensors, return to the engine. It also split the batch into sequences that speculate and ones that do not (for example, sequences too long for the draft), and handled profiling of KV blocks when the draft model has its own KV cache.

The loop is **synchronous**: the proposer needs to know what the target accepted last step before proposing again.

### Proposers

- **Draft model (`MultiStepWorker`):** runs the small model autoregressively k times in a loop.
- **N-gram (`NGramWorker`):** searches the prompt and generated text for a matching window and proposes what followed.
- The menu of possible proposers: staged, tree and cascading draft models, Medusa, EAGLE, MLP speculators (IBM), lookahead (Jacobi) decoding, prompt and retrieval-grounded speculation.

**Hard requirement:** proposer and target must share a **tokenizer**, because rejection sampling compares probabilities over the same vocabulary.

### Verifiers

- Lossless rejection sampling (the only one in vLLM at the time).
- Lossy options: typical acceptance (Medusa), greedy acceptance (accept a token only if it equals the target's argmax; TGI used this). Cade expected rejection sampling to do better at higher temperatures.

### Top-1 vs tree speculation

vLLM proposed **top-1**: one continuation per sequence. Tree speculation (popularized by Medusa) proposes several candidates per position, so a wrong top choice can still be saved by the second, but needs an attention mask kernel that vLLM's paged attention did not have then.

## 5. State at the Time

The framework was complete with correctness tests but **not yet fast** in open source; Anyscale's 50% gain relied on optimizations still in their fork. Cade's advice then: do not deploy it to production yet.

## Key Points to Retain

- Speculation trades FLOPs for fewer weight loads. It only pays while decode is memory-bound, which is why the vLLM blog saw speedups at QPS 1 and slowdowns at high QPS.
- Expected latency = step time / accepted tokens per step. Speculation can make each step slower and still win.
- Watch the **acceptance rate** (and tokens per step) during the run, not only latency. It explains why a run got faster or slower.
- Three speculative tokens was a production default; it is a sensible starting `num_speculative_tokens` for Wednesday before sweeping it.
- For my L40S: one BF16 decode step at one request is 21.7 ms (Week 6). With 3 proposals at a 70% acceptance rate, the textbook estimate (Leviathan et al.: expected tokens per step = (1 - a^(k+1)) / (1 - a)) is about 2.5 tokens per step; the EAGLE-3 speculator I will use reports 2.1 to 2.5 at k=3 on its model card. If the step grows to about 30 ms with drafting and verification, that is about 12 to 14 ms per token. That estimate is what Wednesday will test.
