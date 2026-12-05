"""vis.py PORT: image prompts on a --vision server: answers, timing, and drafted against "draft": false."""
import base64, json, struct, sys, time, urllib.request, zlib
URL = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
R, G, B, W, K, Y = (220, 20, 20), (20, 160, 60), (20, 60, 220), (245, 245, 245), (10, 10, 10), (240, 220, 30)

def png(w, h, colour_at):
    raw = b"".join(b"\x00" + b"".join(bytes(colour_at(x, y)) for x in range(w)) for y in range(h))
    def ch(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")).decode()

def circle(x, y):
    return R if (x - 256) ** 2 + (y - 256) ** 2 < 120 ** 2 else W

CASES = [
    ("halves", png(256, 128, lambda x, y: R if x < 128 else B), "Which colour is on the left half and which on the right half? Answer exactly: left=<colour>, right=<colour>", ["red", "blue"]),
    ("stripes", png(240, 240, lambda x, y: (G, W, K)[y // 80]), "The image has three horizontal stripes. Name their colours from top to bottom, comma separated.", ["green", "white", "black"]),
    ("quadrants", png(1024, 1024, lambda x, y: ((R, G), (B, Y))[y // 512][x // 512]), "The image has four coloured quadrants. Give the colour of each: top-left, top-right, bottom-left, bottom-right.", ["red", "green", "blue", "yellow"]),
    ("shape", png(512, 512, circle), "Describe the image in two sentences: what shape is shown, what colour is it, and what is the background colour?", ["circle", "red", "white"]),
]

def chat(img, text, draft, sampled, n=200):
    b = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}, {"type": "text", "text": text}]}],
         "max_tokens": n, "draft": draft, "chat_template_kwargs": {"enable_thinking": False}}
    b.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 4242} if sampled else {"temperature": 0})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read()[:300]!r}", 0, 0
    m = r["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), r["usage"], time.time() - t, r["usage"]["completion_tokens"]

ok = eq = eqs = 0
for name, img, text, want in CASES:
    a, u, dt, n = chat(img, text, True, False)
    if a is None:
        print(f"vision {name}: FAILED {u}", flush=True); continue
    right = all(w in a.lower() for w in want)
    b, _, dtb, _ = chat(img, text, False, False)
    sa, _, _, _ = chat(img, text, True, True); sb, _, _, _ = chat(img, text, False, True)
    ok += right; eq += a == b; eqs += sa == sb
    print(f"vision {name}: {'RIGHT' if right else 'WRONG'} prompt_tokens {u['prompt_tokens']} drafted {dt:.2f}s plain {dtb:.2f}s ({n} tok); greedy drafted==plain {a == b}; sampled drafted==plain {sa == sb}; reply: {a[1:].strip()[:160]!r}", flush=True)
# a longer image answer for decode speed with image rows in the context
a, u, dt, n = chat(CASES[3][1], "Write a 300-word story inspired by this image.", True, False, 500)
if a is not None: print(f"vision story: {n} tok in {dt:.2f}s = {n / dt:.1f} tok/s end to end (prompt_tokens {u['prompt_tokens']})")
print(f"vision summary: right {ok}/{len(CASES)}, greedy equal {eq}/{len(CASES)}, sampled equal {eqs}/{len(CASES)}")
