"""summary.py: the llama-benchy result files in this folder side by side.
Per test: generation tok/s (one stream: the request's own; several: the best one-second window of all streams),
per-request generation tok/s, the time to the first token with text (ms) and the prompt tok/s that follows from it."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ("ornith-vllm", "tensorfold-dflash2", "tensorfold-mtp")

def load(name):
    d = json.load(open(os.path.join(HERE, name + ".json")))
    return {(b["prompt_size"], b["response_size"], b["concurrency"]): b for b in d["benchmarks"] if not b.get("is_context_prefill_phase")}

R = {n: load(n) for n in NAMES}
for key in sorted(R[NAMES[0]]):
    print("prompt %d, out %d, streams %d" % key)
    for n in NAMES:
        b = R[n][key]
        ttft = b["e2e_ttft"]
        print("   %-19s total %6.1f  peak %5.0f  per request %6.1f  first token %5.0f +- %4.0f ms  prompt %5.0f tok/s" % (
            n, b["tg_throughput"]["mean"], b["peak_throughput"]["mean"], b["tg_req_throughput"]["mean"],
            ttft["mean"], ttft["std"], key[0] * key[2] / (max(ttft["values"]) / 1000)))
