# Qwen4-35B-A3B + DFlash2 on one DGX Spark: receipts for branch `qwen4-a3b-dflash2`

Measured 2026-12-04 and 2026-12-05 on one DGX Spark (GB10, sm_121, CUDA 13.0), built with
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

| Receipt | Commit | Tool | Result |
|---|---|---|---|
| [`default-path/`](default-path/perf-receipt.json) | `7815c4ef` | `tools/perf_receipt.py`, fork binary vs branch binary, no branch switches, checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` | Tokens equal on all four prompts; drafted equals plain; 80.6 → 86.4 tok/s (+7.2%, base-vs-base noise 2.8%). |
| [`recommended/`](recommended/perf-receipt.json) | `e41901f6` | `tools/perf_receipt.py`, the branch binary with switches unset vs set, checkpoint `local-inference-lab/Qwen4-35B-A3B-NVFP4@42496ec4a707`, two ABBA blocks | 96.9 → 110.5 tok/s (+14.0%, noise 1.6%). Tokens differ from the unset run, as expected: dense weights are re-quantized. Drafted equals plain. |
| [`decode/decode.json`](decode/decode.json) | `e41901f6` | `tools/bench_openai.py`, 256 tokens, 3 reps, greedy, recommended switches | 107.7 tok/s (code), 104.0 tok/s (chat, thinking off). |
| [`decode/concurrent.json`](decode/concurrent.json) | `e41901f6` | `tools/bench_concurrent.py --levels 1,4 --alone --serial`, recommended switches | 1 stream 107.7 / 103.8 tok/s; 4 streams 325.4 / 292.2 tok/s aggregate. Each concurrent reply equals its solo run (30 of 30) and each solo run equals `"draft": false` (4 of 4). |

Also checked on `e41901f6` with the recommended switches, by a separate client: a reply with drafting on equals the
same request with `"draft": false` on six prompts (prose, code, maths, essay, SQL, chat; 200 tokens), greedy (6 of
6) and sampled with a fixed seed at temperature 1.0, top_p 0.95, top_k 20 (6 of 6).

## Images, resumed prompts and quality (2026-12-05)

One more run of the `e41901f6` binary with the recommended switches, two streams, a 131,072-token context and an
8 GiB prompt cache. The clients are small scripts of this branch's author, not project tools; they and the log are in
[`vision-resume/`](vision-resume/checks.txt).

| Check | Result |
|---|---|
| `--vision` with the DFlash2 drafter | Loads: model 27.47 GiB against 25.96 GiB without it; 4 images a request by default. |
| Image prompts ([`vis.py`](vision-resume/vis.py): four generated PNGs, 107 to 1,075 prompt tokens) | 4 of 4 answered correctly. Drafted equals `"draft": false`: greedy 4 of 4, sampled with a fixed seed 4 of 4. |
| Resumed against fresh ([`resume.py`](vision-resume/resume.py): four conversations, 110 to 11,687 prompt tokens) | The last turn's reply after an earlier turn was served and cached equals the reply of a cold server: 8 of 8 (greedy and seeded sampled). The fresh replies came from a server without `--vision`, the resumed ones from one with it. |
| Drafted against `"draft": false` on text, `--vision` on, prompt cache on | Greedy 6 of 6, sampled with a fixed seed 6 of 6. |
| Quality (a private set: tool calls, agent steps, GSM8K, MMLU-Pro; sampled at temperature 1.0) | 20/20, 6/6, 39/40, 55/70. |

Limits of the image check: PNG only (the container had no `libturbojpeg` or `libwebpdecoder`, so JPEG and WebP were
not exercised), flat-colour generated pictures only, and one speed figure: a 360-token reply about an image took
5.64 s end to end (63.8 tok/s including the image and prompt passes).

## A defect these receipts found, fixed in `e41901f6`

At `7815c4ef` the recommended switches broke the drafted-equals-plain contract: `perf_receipt.py --check-draft` and
`bench_concurrent.py --serial` both reported different tokens. A per-switch bisect isolated
`TF_FLASHNEXT_HEAD_FULL_MXFP8`: undrafted rounds did not say whether their rows were greedy, and the MXFP8 copy of
the output head scored them, while drafted windows used the exact BF16 two-stage head. Since `e41901f6` only rows
known to be sampled whole rows take the copy. No other switch showed a difference when tested alone.

## Not run

- `tensorfold benchmark` (community-v2): the managed run refuses `model_type qwen4_moe`, and the attached run
  still asks for a model ID this build does not list.
- `tools/exact_restarts.py`: needs a raw-logit recording to select near-tie prompts; none was made. Resumed versus
  fresh prompts are therefore checked only by the separate client above, not on near-tie prompts.
- Cold prefill at 2k, 8k, 32k and 64k with the project's clients. A separate client measured time to first token
  with the recommended switches at `7815c4ef`: 6.26 s at 32,000 prompt tokens and 19.8 s at 100,000.

## Notes on the receipts

- Both binaries were started through a two-line wrapper script that sets the environment, so the
  `*_binary_sha256` fields in the perf receipts are the wrappers' hashes. The binaries themselves:
  fork v1.1 `de4cee42c0211b48e4954ad4353e4fa15500d2a5d0b32b1f34260cb309d963b0`,
  branch at `7815c4ef` `9e31e268f1e6663d3e2b2025f75527875874a7fec86cfb87a191e5baa21e7795`,
  branch at `e41901f6` `93f572edfea915507dc0c65ee51b5e067cf73a8c59f1e004f7106f75c42155e6`.
- The fork binary cannot load the `local-inference-lab` checkpoint (a stitched group mixes MXFP8 and BF16 parts;
  the branch adds that loader), so the fork-vs-branch comparison uses the fork's own checkpoint.
- In the recommended receipt base and head are the same commit; only the environment differs.
- `decode/holds.txt`: the drafter's verified windows by depth during the served checks.
