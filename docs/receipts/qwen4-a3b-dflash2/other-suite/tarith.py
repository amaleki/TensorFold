"""tarith.py PORT MODEL LABEL OUTDIR easy N | hard BUDGET_S MAXN | cmp A B easy|hard
easy: N items "a * b + c - d" (2-digit a, b; 3-digit c, d), greedy, thinking off, seed 77001.
hard: "a * b + c" (3-digit a, b; 4-digit c), greedy, thinking on, seed 4242, stops starting items after BUDGET_S.
cmp: paired comparison of two labels on the items both answered (exact two-sided McNemar)."""
import json, math, random, re, sys, time, urllib.request
PORT, MODEL, LABEL, OUT, MODE = sys.argv[1:6]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
def ask(q, think):
    body = {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 4000 if think else 64, "temperature": 0,
            "reasoning_effort": "high" if think else "none", "chat_template_kwargs": {"enable_thinking": think}}
    j = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    return j["choices"][0]["message"].get("content") or "", (j.get("usage") or {}).get("completion_tokens") or 0
def right(text, want):
    nums = re.findall(r"-?\d[\d,]*", text)
    return bool(nums) and nums[-1].replace(",", "") == str(want)
if MODE == "cmp":
    a_, b_, kind = LABEL, sys.argv[6], sys.argv[7]
    A, B = (json.load(open(f"{OUT}/arith_{x}_{kind}.json")) for x in (a_, b_))
    n = min(len(A), len(B)); A, B = A[:n], B[:n]
    b = sum(x["ok"] and not y["ok"] for x, y in zip(A, B)); c = sum(y["ok"] and not x["ok"] for x, y in zip(A, B))
    m = b + c
    p = min(1.0, 2 * sum(math.comb(m, k) for k in range(0, min(b, c) + 1)) / 2 ** m) if m else 1.0
    print(f"arith {kind} paired on {n} items: {a_} {sum(x['ok'] for x in A)}/{n}, {b_} {sum(x['ok'] for x in B)}/{n}; only {a_} right {b}, only {b_} right {c}, exact McNemar p = {p:.3f}")
    sys.exit()
res, t0, tok = [], time.time(), 0
if MODE == "easy":
    rng = random.Random(77001)
    for _ in range(int(sys.argv[6])):
        a, b, c, d = rng.randint(12, 99), rng.randint(12, 99), rng.randint(100, 999), rng.randint(100, 999)
        text, n = ask(f"Compute {a} * {b} + {c} - {d}. Reply with only the final number.", False)
        res.append({"want": a * b + c - d, "text": text[-80:], "ok": right(text, a * b + c - d)}); tok += n
else:
    rng = random.Random(4242); budget = float(sys.argv[6])
    for _ in range(int(sys.argv[7])):
        a, b, c = rng.randint(112, 987), rng.randint(112, 987), rng.randint(1000, 9999)
        if time.time() - t0 > budget: break
        text, n = ask(f"Compute {a} * {b} + {c}. Reply with only the final number.", True)
        res.append({"want": a * b + c, "text": text[-80:], "ok": right(text, a * b + c), "tokens": n}); tok += n
json.dump(res, open(f"{OUT}/arith_{LABEL}_{MODE}.json", "w"), indent=1)
el = time.time() - t0
print(f"arith {MODE} {LABEL}: {sum(x['ok'] for x in res)}/{len(res)} correct in {el:.0f}s, {tok} tokens, {tok / el:.0f} tok/s end to end", flush=True)
