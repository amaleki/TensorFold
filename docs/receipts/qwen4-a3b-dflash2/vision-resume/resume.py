"""resume.py PORT fresh|resumed FILE: the same final request, sent to a cold server (fresh) or after a shorter request
of the same conversation has been served and cached (resumed). 'resumed' compares against FILE written by 'fresh'."""
import json, sys, urllib.request
URL = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
mode, path = sys.argv[2], sys.argv[3]
DOC = " ".join(f"Section {i}: the pump station at kilometre {i * 7} reports flow {1000 + i * 13} litres per minute, pressure {40 + i % 9} bar, and was last serviced in week {1 + i % 52}." for i in range(1, 181))
CONV = [
    ("short", "Name three properties of a good hash function.", "Determinism, uniform distribution, and resistance to collisions.", "Explain the second one in more detail with an example.",
     "Uniform distribution means outputs spread evenly over the range, so buckets fill at similar rates.", "Now write a short Python function that measures it for a given hash."),
    ("code", "Write a Python function that merges two sorted lists.", "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]: out.append(a[i]); i += 1\n        else: out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]",
     "Add type hints.", "def merge(a: list[int], b: list[int]) -> list[int]: ...", "Now write pytest tests for it, including empty inputs."),
    ("long", "Here is a maintenance report.\n\n" + DOC + "\n\nWhich section has the highest flow?", "Section 180, with 3340 litres per minute.", "And the lowest?",
     "Section 1, with 1013 litres per minute.", "Summarise the servicing pattern across the sections in one paragraph."),
    ("long2", "Read this report carefully.\n\n" + DOC[::-1][:9000] + "\n\n" + DOC + "\n\nHow many sections are there?", "There are 180 sections.", "What is the pressure in section 9?",
     "Section 9 reports a pressure of 40 bar.", "List the sections at kilometre 70, 140 and 210 with their flow figures."),
]
def chat(msgs, n, sampled):
    b = {"messages": msgs, "max_tokens": n, "chat_template_kwargs": {"enable_thinking": False}}
    b.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 777} if sampled else {"temperature": 0})
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    m = r["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), r["usage"]
def U(t): return {"role": "user", "content": t}
def A(t): return {"role": "assistant", "content": t}
out = {}
old = json.load(open(path)) if mode == "resumed" else {}
same = total = 0
for name, u1, a1, u2, a2, u3 in CONV:
    for sampled in (False, True):
        key = f"{name}/{'sampled' if sampled else 'greedy'}"
        if sampled and not u1.startswith("(Second pass.) "): u1 = "(Second pass.) " + u1  # no cached prefix shared with the greedy pass
        if mode == "resumed":  # serve the conversation one turn shorter first, so its state is cached
            _, up = chat([U(u1), A(a1), U(u2)], 8, sampled)
        text, us = chat([U(u1), A(a1), U(u2), A(a2), U(u3)], 200, sampled)
        out[key] = text
        if mode == "resumed":
            total += 1; same += text == old.get(key)
            cached = (us.get("prompt_tokens_details") or {}).get("cached_tokens")
            print(f"resume {key}: {'EQUAL' if text == old.get(key) else 'DIFF'} prompt_tokens {us['prompt_tokens']} cached {cached}", flush=True)
        else:
            print(f"fresh {key}: prompt_tokens {us['prompt_tokens']} cached {(us.get('prompt_tokens_details') or {}).get('cached_tokens')}", flush=True)
if mode == "fresh": json.dump(out, open(path, "w"))
else: print(f"resume summary: {same}/{total} equal to fresh")
