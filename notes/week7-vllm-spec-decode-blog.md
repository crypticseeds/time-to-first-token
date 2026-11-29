# Week 7 Mon: How Speculative Decoding Boosts vLLM Performance

Source: [How Speculative Decoding Boosts vLLM Performance by up to 2.8x](https://blog.vllm.ai/2024/10/17/spec-decode.html), vLLM Team, 2024-10-17. Based on a vLLM Office Hours session ([slides](https://docs.google.com/presentation/d/1wUoLmhfX6B7CfXy3o4m-MdodRL26WvY3/edit#slide=id.p1), [recording](https://youtu.be/eVJBFajJRIU)).

## Main Idea

Speculative decoding gives up to 2.8x faster generation at QPS 1 and up to 1.8x **slower** generation at high QPS, on the same model and hardware. The speedup headline is the less useful half. **The crossover is the finding.**

## 1. How It Works

Decoding normally makes one target-model forward pass per token. With speculation:

1. A **draft** proposes several tokens, one by one.
2. The **target** verifies all of them in **one** forward pass.
3. Tokens up to the first wrong guess are accepted; the target supplies the correct token at the first mismatch.

Example from the post: the draft proposes `I like cooking and traveling`, the target rejects `cooking` (it wanted `playing`), so the step emits `I like playing`: three tokens for one target pass.

## 2. vLLM's Implementation

Speculation is built into **continuous batching**:

- **Draft runner** runs the proposer.
- **Target runner** runs the verification pass.
- The **scheduler** was changed to hold several token slots per sequence in one forward pass.
- The **memory manager** holds KV cache for both the draft and the target.

## 3. Three Families of Proposers

| Family | How it proposes | Best for | Catch |
|---|---|---|---|
| Draft model | A small model of the same family (e.g. Llama 68M for Llama 2 70B) | General text | Needs the **same vocabulary**; for Llama 3 suitable drafts were hard to find |
| Prompt lookup (n-gram) | Matches the last n tokens against the prompt and copies what followed | Summarization, QA, anything that repeats the prompt | Useless when the output does not echo the input |
| Medusa / EAGLE / MLP speculator | Extra heads on the target predict later positions from its last hidden state | No separate model | Still maturing when the post was written |

## 4. Results

Llama 3 70B on 4x H100:

| Workload | Proposer | QPS 1 | High QPS |
|---|---|---|---|
| ShareGPT (chat) | Draft model `turboderp/Qwama-0.5B-Instruct` | **1.5x faster** | **1.4x slower** |
| CNN/DailyMail (summaries) | N-gram | **2.8x faster** | **1.8x slower** |

Why it reverses: at high QPS the GPU is already compute-bound. Proposing and verifying tokens that end up rejected is extra compute, and there is no idle compute left to absorb it.

Note the order: the method that gained most at low load (n-gram on summaries) also lost most at high load. More speculation means more to lose.

## 5. What Was Coming: Dynamic Speculation

vLLM planned **dynamic speculative decoding** ([paper](https://arxiv.org/abs/2406.14066), [RFC](https://github.com/vllm-project/vllm/issues/4565)): shorten the proposal length when load is high, but less so when acceptance is high, so speculation is never a net loss.

## 6. Config at the Time

The post's examples use the old flat arguments (`speculative_model="facebook/opt-125m"`, `num_speculative_tokens=5`, `speculative_model="[ngram]"`, `speculative_draft_tensor_parallel_size=1`). vLLM 0.21 replaced them with one `--speculative-config` JSON object (see the [docs note](week7-vllm-spec-decode-docs.md)).

## Key Points to Retain

- Report speculative decoding as a curve over request rate, not as one speedup number. The rate where it crosses 1.0x is the result.
- The gain depends on the **workload**: n-gram wins on summaries because outputs copy inputs; on chat it would do little. A chat dataset is the right test for a draft model.
- The slowdown at high QPS is not a bug: speculation spends compute to save memory-bandwidth-bound steps, and at saturation compute is what is scarce.
- My Wednesday setup is the modern version of the post's ShareGPT row: an EAGLE-3 speculator trained for Qwen3-8B, on chat data, on one L40S instead of 4x H100. The chat data is MT-Bench, not ShareGPT, because the speculator was trained on ShareGPT and would look better than it is. The post's 1.5x at QPS 1 came from a plain draft model on a 70B target; an 8B target leaves less room, because any drafter costs proportionally more.
