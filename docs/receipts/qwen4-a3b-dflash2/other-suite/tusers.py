"""tusers.py PORT MODEL LABEL OUTDIR [levels]: n users each asking for a 512-token essay at once, sampled
(temperature 0.7, top_p 0.8, top_k 20), thinking off, three runs a level; aggregate = all tokens / wall time."""
import json, statistics, sys, threading, time, urllib.request
PORT, MODEL, LABEL, OUT = sys.argv[1:5]
LEVELS = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "1,2,4,8").split(",")]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
GPU = ("Write a detailed, multi-section technical essay (at least 1500 words) on the history of the GPU, from "
       "fixed-function graphics pipelines to modern AI accelerators. Use headings.")

def chat(content):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 512, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.7, "top_p": 0.8, "top_k": 20}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    first = last = None; usage = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]": continue
            ev = json.loads(line[5:].strip())
            if ev.get("usage"): usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if (ch.get("delta") or {}).get("content"):
                    now = time.perf_counter(); first = first or now; last = now
    n = usage.get("completion_tokens", 0)
    return n, ((n - 1) / (last - first) if first and last and last > first and n > 1 else 0.0)

chat("Say hi.")
out = []
for n in LEVELS:
    aggs, per = [], []
    for rep in range(3):
        res = [None] * n
        def run(i): res[i] = chat(GPU + f" (Variant {rep}-{i})")
        t0 = time.perf_counter(); th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
        [t.start() for t in th]; [t.join() for t in th]; wall = time.perf_counter() - t0
        aggs.append(sum(r[0] for r in res) / wall); per += [r[1] for r in res]
    e = {"users": n, "agg_median": round(statistics.median(aggs), 1), "aggs": [round(a, 1) for a in aggs], "per_stream_median": round(statistics.median(per), 1)}
    out.append(e); print(f"users {LABEL} {n}: aggregate {e['agg_median']} tok/s (runs {e['aggs']}), per stream {e['per_stream_median']}", flush=True)
json.dump(out, open(f"{OUT}/users_{LABEL}.json", "w"), indent=1)
