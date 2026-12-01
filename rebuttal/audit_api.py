# WHY: gpt-4.1-mini sometimes writes "####" as a heading. If the extractor reads a heading number as the answer,
#      a correct solution is scored wrong and the result is an artifact. This shows the real outputs so we can check.
# PROCESS: read the saved calls; use the same extractor as run_api_model.py; count how the "####" marker is used;
#          flag outputs where the extracted answer differs from the last number in the text (possible misread);
#          print the end of flagged outputs, of original problems scored wrong, and of control pairs that changed.
# RESULT: counts first, then short text samples. In each sample compare "extracted" with what the text really says.
import json, re, sys, random
from run_api_model import unified, norm, HASH
random.seed(0)
R = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def lastnum(t):
    m = NUM.findall(t or ""); return norm(m[-1]) if m else None
flag, nm = [], {0: 0, 1: 0, 2: 0}
for r in R:
    r["a"], r["strict"], r["rob"] = unified(r["text"]); k = len(HASH.findall(r["text"])); nm[min(k, 2)] += 1
    r["heading"] = bool(re.search(r"####\s*[A-Za-z]", r["text"]))
    if r["rob"] and r["a"] != lastnum(r["text"]): flag.append(r)
print(f"calls {len(R)}; numeric '####' matches per output: none {nm[0]}, one {nm[1]}, two or more {nm[2]}")
print(f"outputs that also use '####' before a word (heading style): {sum(r['heading'] for r in R)}")
print(f"unreadable outputs: {sum(not r['rob'] for r in R)}; hit the token cap: {sum(r['finish']=='length' for r in R)}")
print(f"extracted answer differs from the last number in the text: {len(flag)} ({100*len(flag)/len(R):.1f}%)")
def show(title, rows, n):
    print(f"\n===== {title}: showing {min(n, len(rows))} of {len(rows)} =====")
    for r in random.sample(rows, min(n, len(rows))):
        print(f"--- {r['key']} | gold {r['gold']} | extracted {r['a']} | finish {r['finish']}\n{r['text'][-260:]}")
show("extracted differs from last number", flag, 12)
show("original problems scored wrong", [r for r in R if r["kind"] == "orig" and r["a"] != norm(r["gold"])], 12)
show("unreadable outputs", [r for r in R if not r["rob"]], 6)
orig = {r["qh"]: r for r in R if r["kind"] == "orig"}
ch = [r for r in R if r["kind"] == "ctrl" and r["qh"] in orig and r["a"] != orig[r["qh"]]["a"]]
print(f"\n===== control pairs whose answer changed: {len(ch)} =====")
for r in ch[:8]:
    o = orig[r["qh"]]; print(f"--- gold {r['gold']} | first run {o['a']} | second run {r['a']}\nFIRST : {o['text'][-150:]!r}\nSECOND: {r['text'][-150:]!r}")
