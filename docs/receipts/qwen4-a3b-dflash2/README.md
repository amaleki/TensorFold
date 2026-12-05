# Qwen4-35B-A3B + DFlash2 on one DGX Spark: receipts for branch `qwen4-a3b-dflash2`

Measured 2026-12-04 on one DGX Spark (GB10, sm_121, CUDA 13.0), branch commit `7815c4ef`, built with
`-Doptimize=ReleaseFast -Dsm=121 -Dflashnext-shape=a3b`. Drafter `RadixArk/Qwen4-35B-A3B-Dflash2` on every run,
65,536-token context, prompt cache off. The base of the branch is the DFlash2 fork
`drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark` v1.1 (`edc796e3`, upstream `c05d9ff3` plus seven patches).

"Recommended switches" below means:

```
TF_FLASHNEXT_DENSE_MXFP8=1 TF_FLASHNEXT_HEAD_FULL_MXFP8=1 TF_FLASHNEXT_PROMPT_FP4_TC=1 TF_FLASHNEXT_GDN_WY=1
TF_FLASHNEXT_QSA_TC=1 TF_FLASHNEXT_PROMPT_EXPERT_TILE=2 TF_FLASHNEXT_WARM_AHEAD=1 TF_FLASHNEXT_TABLE_WARM=1
TF_FLASHNEXT_MOE_B16=1 TF_FLASHNEXT_CHUNK_SOLO=8192
```

## Results

| Receipt | Tool | Result |
|---|---|---|
| [`default-path/`](default-path/perf-receipt.json) | `tools/perf_receipt.py`, fork binary vs branch binary, no branch switches, checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` | Tokens equal on all four prompts; drafted equals plain; 80.6 → 86.4 tok/s (+7.2%, base-vs-base noise 2.8%). |
| [`recommended/`](recommended/perf-receipt.json) | `tools/perf_receipt.py`, the branch binary with switches unset vs set, checkpoint `local-inference-lab/Qwen4-35B-A3B-NVFP4@42496ec4a707`, two ABBA blocks | 96.9 → 110.4 tok/s (+14.0%, noise 0.9%). Tokens differ from the unset run, as expected: dense weights are re-quantized. **Drafted does not equal plain** on `prose_greedy` (see below). |
| [`decode/decode.json`](decode/decode.json) | `tools/bench_openai.py`, 256 tokens, 3 reps, greedy, recommended switches | 108.3 tok/s (code), 104.4 tok/s (chat, thinking off). |
| [`decode/concurrent.json`](decode/concurrent.json) | `tools/bench_concurrent.py --levels 1,4 --alone --serial`, recommended switches | 1 stream 108.3 / 104.4 tok/s; 4 streams 317.8 / 292.6 tok/s aggregate. Each concurrent reply equals its solo run (30 of 30). **The solo run does not equal `"draft": false`** on either prompt. |

## Known failure: drafted output differs from undrafted output with the recommended switches

TensorFold's contract is that a drafted reply equals the same engine's `"draft": false` reply token for token.
With no branch switches set that holds (default-path receipt). With the recommended switches it does not: both
`perf_receipt.py --check-draft` and `bench_concurrent.py --serial` report a difference. Which switch causes it has
not been isolated. Until it is, treat the recommended switches as changing greedy output depending on drafting.

## Not run

- `tensorfold benchmark` (community-v2): the managed run refuses `model_type qwen4_moe`, and the attached run
  still asks for a model ID this build does not list.
- `tools/exact_restarts.py`: needs a raw-logit recording to select near-tie prompts; none was made.
- Cold prefill at 2k, 8k, 32k and 64k with the project's clients. A separate client measured time to first token
  on this build with the recommended switches: 6.26 s at 32,000 prompt tokens and 19.8 s at 100,000.

## Notes on the receipts

- Both binaries were started through a two-line wrapper script that sets the environment, so the
  `*_binary_sha256` fields in the perf receipts are the wrappers' hashes. The binaries themselves:
  fork v1.1 `de4cee42c0211b48e4954ad4353e4fa15500d2a5d0b32b1f34260cb309d963b0`,
  branch `9e31e268f1e6663d3e2b2025f75527875874a7fec86cfb87a191e5baa21e7795`.
- The fork binary cannot load the `local-inference-lab` checkpoint (a stitched group mixes MXFP8 and BF16 parts;
  the branch adds that loader), so the fork-vs-branch comparison uses the fork's own checkpoint.
- In the recommended receipt base and head are the same commit; only the environment differs.
- `decode/holds.txt`: the drafter's verified windows by depth during the decode and concurrency runs.
