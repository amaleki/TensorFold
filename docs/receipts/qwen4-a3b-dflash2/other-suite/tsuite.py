"""tsuite.py PORT MODEL LABEL OUTDIR SUITE.json [passes]: a 16-prompt suite, greedy, thinking off, one stream.
Decode rate of a prompt = (completion_tokens - 1) / (last token time - first token time). Prints the mean of the
per-prompt rates and the weighted rate (total tokens / total decode seconds), per pass."""
import json, sys, time, urllib.request
PORT, MODEL, LABEL, OUT, SUITE = sys.argv[1:6]
PASSES = int(sys.argv[6]) if len(sys.argv) > 6 else 1
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
prompts = json.load(open(SUITE, encoding="utf-8"))["prompts"]

def run(p):
    body = {"model": MODEL, "messages": p["messages"], "max_tokens": 1024, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}}
    for k in ("tools", "tool_choice"):
        if k in p: body[k] = p[k]
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = []; err = None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]": continue
                ev = json.loads(line[5:].strip())
                if ev.get("usage"): usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    c = d.get("content") or d.get("reasoning_content") or ""
                    if not c and d.get("tool_calls"):
                        c = "".join((t.get("function") or {}).get("arguments") or (t.get("function") or {}).get("name") or "" for t in d["tool_calls"])
                    if c:
                        now = time.perf_counter(); first = first or now; last = now; text.append(c)
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code} {e.read()[:200]!r}"
    n = usage.get("completion_tokens", 0)
    dt = (last - first) if first and last and last > first else None
    return {"id": p["id"], "type": p["type"], "n": n, "decode_s": dt, "rate": (n - 1) / dt if dt and n > 1 else None,
            "ttft_s": first - t0 if first else None, "text": "".join(text), "err": err}

allp = []
for k in range(PASSES):
    res = [run(p) for p in prompts]
    ok = [r for r in res if r["rate"]]
    by = {}
    for r in ok: by.setdefault(r["type"], []).append(r["rate"])
    mean = sum(r["rate"] for r in ok) / len(ok) if ok else 0
    wt = sum(r["n"] - 1 for r in ok) / sum(r["decode_s"] for r in ok) if ok else 0
    print(f"suite {LABEL} pass {k + 1}: mean {mean:.1f} weighted {wt:.1f} tok/s over {len(ok)}/{len(res)} prompts; " +
          ", ".join(f"{t} {sum(v) / len(v):.1f}" for t, v in by.items()), flush=True)
    for r in res:
        if not r["rate"]: print(f"   no rate for {r['id']}: n={r['n']} err={r['err']}", flush=True)
    allp.append(res)
json.dump(allp, open(f"{OUT}/suite_{LABEL}.json", "w"), indent=1)
