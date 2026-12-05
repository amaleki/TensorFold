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

## Another repository's tests (2026-12-05)

[`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) publishes TensorFold
results for this model on one DGX Spark in two profiles (lossless, and "fast" with MXFP8 dense weights), with a
16-prompt suite, a multi-user test and an arithmetic probe. The same tests were run on the `e41901f6` binary, with the
switches unset and with the recommended switches. Their columns are their published figures from their machine, not
re-measured here.

16-prompt suite (their `tensorfold/prompts/suite.json`, greedy, thinking off, one stream, first pass, tok/s):

| | This branch, switches unset | This branch, recommended | Theirs, lossless | Theirs, fast |
|---|---|---|---|---|
| Mean of the per-prompt rates | 117.8 | 123.7 | 96.7 | 109.6 |
| Weighted (all tokens / all decode seconds) | 90.3 | 96.5 | 74.4 | 87.6 |
| Code | 161.7 | 163.6 | 128.3 | 150.4 |
| Maths | 163.7 | 177.9 | 143.7 | 162.7 |
| JSON | 180.6 | 191.1 | 157.2 | 164.0 |
| Prose | 75.9 | 80.1 | 58.9 | |

Users at once (one 512-token essay each, temperature 0.7, top_p 0.8, top_k 20, thinking off, median of three runs,
aggregate tok/s):

| Users | This branch, switches unset | This branch, recommended | Theirs, lossless | Theirs, fast |
|---|---|---|---|---|
| 1 | 66.9 | 77.2 | 57.0 | 67.1 |
| 2 | 101.5 | 117.7 | 89.4 | 100.2 |
| 4 | 152.6 | 159.5 | 138.9 | 156.2 |
| 8 | 199.3 | 218.7 | 188.1 | 212.5 |

Arithmetic (their items and seeds, greedy):

| Test | Switches unset | Recommended |
|---|---|---|
| 400 items `a * b + c - d`, thinking off, 64 tokens | 215 | 274 |
| 200 items `a * b + c` (3-digit a and b), thinking on | 200 | 200 |

On the 400 items the two runs disagree on 129 (94 right only with the switches, 35 only without; exact McNemar
p < 0.001). Re-quantized weights are not expected to improve arithmetic, and the switched run wrote more tokens an
answer (35.5 against 28.3), so this is read as "the switches change answers on this probe and show no loss", not as a
gain. Their fast profile lost on the same probe (210 against 237).

How this run differs from theirs: their suite runner is not published, so the clients here
([`tsuite.py`](other-suite/tsuite.py), [`tusers.py`](other-suite/tusers.py), [`tarith.py`](other-suite/tarith.py)) follow
their description, with a 1,024-token reply limit where theirs is not stated; context 131,072 with eight streams and no
prompt cache (theirs 262,144); checkpoint `local-inference-lab/Qwen4-35B-A3B-NVFP4` in both columns (theirs
`RadixArk/Qwen4-35B-A3B-NVFP4`); "switches unset" still sets `TF_FLASHNEXT_TABLE_WARM=1`, as their lossless profile
does. A third run added `TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1` to the recommended switches: suite mean 123.6,
users 77.7 / 115.4 / 172.6 / 217.8. The log is [`other-suite/checks.txt`](other-suite/checks.txt).

## llama-benchy (2026-12-05)

[llama-benchy](https://github.com/eugr/llama-benchy) 0.4.0, the tool behind the Spark Arena leaderboard:
`--pp 2048 8192 --tg 128 512 --concurrency 1 2 4 --runs 3 --no-cache --latency-mode generation`. Its workload is the
continuation of a prose book at each server's default sampling (TensorFold here: temperature 1.0, top_p 0.95, top_k 20), thinking as
served. Result files and a summary script are in [`llama-benchy/`](llama-benchy/summary.py).

- `tensorfold-dflash2`: the `e41901f6` binary, recommended switches, four streams, 131,072-token context.
- `tensorfold-mtp`: the same without `--drafter`, which serves the checkpoint's MTP drafts.
- `ornith-vllm`: a different model of the same size on the same machine, `ornith-ai/Ornith-1.5-35B-A3B-NVFP4` on vLLM
  0.31.0 (NGC 26.10) with MTP drafts of 3 tokens, an fp8 KV cache and 8 sequences. It was serving other requests at
  the time, so its figures may be low.

Generation, one stream (tok/s, mean of three runs):

| Prompt / out | TensorFold + DFlash2 | TensorFold + MTP | Ornith on vLLM |
|---|---|---|---|
| 2,048 / 128 | 103.7 | 87.7 | 100.6 |
| 2,048 / 512 | 88.1 | 87.6 | 96.2 |
| 8,192 / 128 | 117.0 | 103.0 | 93.8 |
| 8,192 / 512 | 101.2 | 88.2 | 90.7 |

Four streams, and prompt reading:

| Measure | TensorFold + DFlash2 | Ornith on vLLM |
|---|---|---|
| Best one-second window of all four streams, 2,048-token prompts | 180 to 195 tok/s | 244 to 250 tok/s |
| The same, 8,192-token prompts | 138 to 170 tok/s | 249 to 258 tok/s |
| Generation per request at four streams | 34 to 48 tok/s | 54 to 56 tok/s |
| Prompt reading (prompt tokens / time to the first token with text) | about 4,850 tok/s | about 7,700 tok/s |
| First token, one stream, 8,192-token prompt | 1.66 s | 1.11 s |

What the tool's own columns mean for TensorFold: the server sends an empty first chunk about 8 ms after the request, so
llama-benchy's "ttfr" and prompt tok/s columns do not measure prompt reading; the tables above use its end-to-end time
to the first token with text instead. Concurrent prompts are read one after another (at four streams the first tokens
arrive 4.2 s +- 1.9 s after the request, against 3.9 s +- 0.4 s on vLLM), and llama-benchy's total counts from the
first stream's first token to the last stream's last, so its totals for TensorFold at two and four streams (68 to
169 tok/s) include the time spent reading the other prompts. That waiting is real for a client.

The drafter accepted 47% of its drafted tokens on this text. The 325 tok/s at four streams in the first table of this
page is `bench_concurrent.py` on short greedy code prompts; both figures stand for their own workload.

For scale, the Spark Arena leaderboard (read 2026-12-05, `tg128`, single node) lists Qwen4-35B-A3B NVFP4 on vLLM at
42.6 tok/s on one stream and 74.7 on two, and Ornith-1.5-35B-A3B NVFP4 on vLLM at 72.9 to 92.9 and 107.2 to 142.9.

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
