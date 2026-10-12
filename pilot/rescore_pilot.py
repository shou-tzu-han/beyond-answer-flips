# WHY: Under Mistral's chat template the model often writes the answer line as "#### #8 <answer>" (copying the
#      instruction's placeholder), which the paper's extractor does not read. To compare raw and chat prompts
#      fairly, both formats are rescored with ONE gold-independent extended rule, and the paired differences are
#      recomputed.
# PROCESS: 1) read the pilot output (pilot/pilot_mistral.jsonl: 100 questions x {raw, chat} x {200, 512} tokens);
#          2) unified = the paper's extractor (stored in the file);
#             extended = take the text after the last "####" up to the end of that line, drop extra "#" and
#             "<answer>" placeholders, and read the first number; keep the unified result when that line has no
#             number, contains an arithmetic expression ("<<"), or the number is glued to a placeholder
#             ("2<multiple of 2>"); no expression is evaluated;
#          3) per (format, budget): coverage and full-sample accuracy under both rules; accuracy on readable;
#          4) paired chat minus raw on the same questions: difference, bootstrap 95% CI (2,000 resamples of
#             questions, seed 0), exact McNemar p; 5) list every output whose answer the extended rule changes.
# RESULT: tables like
#           raw  512 unified  cov 84 acc 47 ... | extended cov 85 acc 48
#           512 coverage  -4 [lo, hi] p ...
#         How to read: the extended rule reads stated answers in new formats, right or wrong, without looking
#         at gold; the change list must be checked by eye. A CI that covers zero means no difference was
#         detected in 100 questions, not that the formats are equivalent.
# DRY-RUN NOTES: verified on the real pilot file; the two misreads of the first extended rule (raw512 item 7,
#         an expression; chat512 item 1007, "2<multiple of 2>") are excluded by the two conditions in step 2.
import json, re, random, sys
from math import comb
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def norm(a):
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except ValueError: return t or None
SIGNED = re.compile(r"(-)?\s*[$€£]?\s*(-)?(\d[\d,]*\.?\d*)")
BAD = re.compile(r"[<>≤≥=+*/×^]|\d[A-Za-z]|[A-Za-z]\d|\d\s*-\s*[$€£]?\s*\d")
BOX = re.compile(r"\\boxed\{\s*\\?\$?\s*(-?\d[\d,]*\.?\d*)\s*\}")
def single_value(seg):
    seg = seg.replace("</answer>", " ").replace("<answer>", " ").replace("#", " ").replace("`", " ").replace("*", " ")
    if BAD.search(seg): return None
    vals = {norm(("-" if (a or b) else "") + c) for a, b, c in SIGNED.findall(seg)}
    return vals.pop() if len(vals) == 1 else None
def extended(r):
    # same extended rule as pilot/score_template_run.py, applied on top of the stored unified answer
    if r["unified"] is not None: return r["unified"]
    t = r["generation"] or ""
    if "####" in t:
        v = single_value(t.rsplit("####", 1)[-1].lstrip("#").split("\n")[0])
        if v is not None: return v
    b = BOX.findall(t)
    if b: return norm(b[-1])
    lines = [l for l in t.split("\n") if "<answer>" in l]
    if lines:
        seg = lines[-1].split("<answer>")[0]
        for sep in (":", "=", " is ", " be "):
            if sep in seg: seg = seg.rsplit(sep, 1)[-1]
        return single_value(seg)
    return None
for r in rows: r["ext"] = extended(r)
def mcn(b, c):
    k = b + c; return 1.0 if k == 0 else min(1.0, 2 * sum(comb(k, j) for j in range(min(b, c) + 1)) / 2 ** k)
print(f"{'fmt':5}{'budget':>7} | {'unified cov':>11}{'acc':>5}{'acc_rd':>7} | {'extended cov':>12}{'acc':>5}{'acc_rd':>7}")
for fmt in ("raw", "chat"):
    for b in (200, 512):
        s = [r for r in rows if r["format"] == fmt and r["budget"] == b]; out = []
        for key in ("unified", "ext"):
            rd = [r for r in s if r[key] is not None]; acc = sum(r[key] == r["gold"] for r in rd)
            out.append(f"{len(rd):11}{acc:5}{100*acc/max(1,len(rd)):7.0f}")
        print(f"{fmt:5}{b:7} | {out[0]} | {out[1].rjust(24)}")
print("\npaired chat minus raw (points), extended rule; bootstrap 95% CI; exact McNemar")
for b in (200, 512):
    R = {r["test_index"]: r for r in rows if r["format"] == "raw" and r["budget"] == b}
    C = {r["test_index"]: r for r in rows if r["format"] == "chat" and r["budget"] == b}
    for name, f in (("coverage", lambda r: r["ext"] is not None), ("full-sample accuracy", lambda r: r["ext"] == r["gold"])):
        bb = sum(f(R[k]) and not f(C[k]) for k in R); cc = sum(f(C[k]) and not f(R[k]) for k in R)
        ks = list(R); rg = random.Random(0); d = []
        for _ in range(2000):
            ss = [rg.choice(ks) for _ in ks]; d.append(100 * sum(f(C[k]) - f(R[k]) for k in ss) / len(ss))
        d.sort()
        print(f"  {b} {name:22} {cc-bb:+4}  [{d[50]:+.0f}, {d[1949]:+.0f}]  raw-only {bb} chat-only {cc}  p {mcn(bb, cc):.3f}")
print("\noutputs whose answer the extended rule changes:")
for r in rows:
    if r["ext"] != r["unified"]:
        g = r["generation"]; k = g.rfind("####")
        print(f"  {r['format']}{r['budget']} item {r['test_index']} gold {r['gold']}: {r['unified']} -> {r['ext']}  | {g[k:k+60]!r}")
