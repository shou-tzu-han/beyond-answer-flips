# WHY: Compare the paper's four-state results between the raw prompt and each model's chat template on the same
#      GSM8K pairs, generated in one environment (pilot/template_matched_run.py). The question is whether the main
#      conclusions hold under the official template: answer change is not net degradation; few cells are
#      significantly hurt-dominant; Hurt is about a third of changes; coverage.
# PROCESS: 1) read full_<model>.jsonl for the three models and template_pairs.jsonl (question text, for clustering);
#          2) score every side under three rules:
#             first    = the main runs' unified rule (first "####" number, else "the answer is N"): PRIMARY;
#             last     = the same with the last parseable marker (GSM-Plus rule);
#             extended = sensitivity rule fixed after the 18-pair smoke run and before the full run, then
#                        tightened after a hand check of 48 outputs (sign kept; no inequality, arithmetic, or
#                        algebra): first, else the line after the last marker if it states ONE plain value,
#                        else the last \boxed{N}, else ONE plain value right before an "<answer>" placeholder
#                        (after the last ":", "=", " is ", " be " on that line);
#          3) per (rule, format, model, perturbation): pairs N, paired coverage, SC/SW/Hurt/Repair/W2W (% of
#             scorable), Delta = (R - H)/n, exact McNemar p; Benjamini-Hochberg over the 15 cells of each
#             (rule, format); the "none" cells are the identity control and are not in the 15;
#          4) pooled shares of answer changes (Hurt, Repair, W2W) over the 15 cells per (rule, format), with a
#             95% bootstrap CI clustered by source question (2,000 resamples, seed 0);
#          5) print side-by-side raw vs chat tables and the list of significant cells.
# RESULT: for each rule, a table with one row per (model, perturbation): raw cov/Delta/pFDR | chat cov/Delta/pFDR,
#         then pooled shares raw vs chat, then identity-control change rates.
#         How to read: the paper's conclusions hold under the template if chat shows (a) answer-change rates far
#         above |Delta|, (b) few significant cells, all hurt-dominant, (c) a Hurt share well below one half.
#         Differences in coverage under "first" but not under "extended" are extraction artifacts of new answer
#         formats, not model behavior.
# DRY-RUN NOTES (verified vs assumed):
#   verified: record fields (format, perturbation_type, gold_answer, original/perturbed_generation,
#             *_answer = first rule) come from pilot/template_matched_run.py; McNemar, BH, and the bootstrap
#             follow analysis/recompute_stats.py; the code ran here on synthetic records.
#   assumed:  the extended rule covers the main new formats seen in the smoke run (Mistral placeholder copies,
#             Qwen \boxed{}); formats not seen there stay unreadable, which is reported, not patched.
import json, re, sys, random
from math import comb
from collections import defaultdict
D, PAIRS = sys.argv[1], sys.argv[2]
MODELS = {"Mistral-7B-Instruct-v0.2": "Mistral", "Qwen2.5-7B-Instruct": "Qwen", "Meta-Llama-3-8B-Instruct": "Llama"}
PTS = ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
BOX = re.compile(r"\\boxed\{\s*\\?\$?\s*(-?\d[\d,]*\.?\d*)\s*\}")
PH = re.compile(r"(-?\d[\d,]*\.?\d*)\s*</?answer>")
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except ValueError: return t or None
def unified(t, which):
    t = t or ""
    if "####" in t:
        m = HASH.findall(t)
        if m: return norm(m[0] if which == "first" else m[-1])
        tail = t.rsplit("####", 1)[-1]; fm = FB.search(tail) or FB.search(t)
        return norm(fm.group(1)) if fm else None
    fm = FB.search(t); return norm(fm.group(1)) if fm else None
SIGNED = re.compile(r"(-)?\s*[$€£]?\s*(-)?(\d[\d,]*\.?\d*)")
BAD = re.compile(r"[<>≤≥=+*/×^]|\d[A-Za-z]|[A-Za-z]\d|\d\s*-\s*[$€£]?\s*\d")   # "10x", "3b": a letter glued to a digit
def single_value(seg):
    # A stated answer must be ONE plain value: no inequality, comparison, arithmetic, or algebra (">104",
    # "$10x - $25", "2<multiple of 2>" are rejected), and the sign is kept ("-$40" -> -40, "€-23" -> -23).
    seg = seg.replace("</answer>", " ").replace("<answer>", " ").replace("#", " ").replace("`", " ").replace("*", " ")
    if BAD.search(seg): return None
    nums = SIGNED.findall(seg)
    vals = {norm(("-" if (a or b) else "") + c) for a, b, c in nums}
    return vals.pop() if len(vals) == 1 else None
def extended(t):
    a = unified(t, "first")
    if a is not None: return a
    t = t or ""
    if "####" in t:                                         # (1) the line after the last marker
        v = single_value(t.rsplit("####", 1)[-1].lstrip("#").split("\n")[0])
        if v is not None: return v
    b = BOX.findall(t)                                      # (2) the last \boxed{N}
    if b: return norm(b[-1])
    lines = [l for l in t.split("\n") if "<answer>" in l]   # (3) a value right before an <answer> placeholder
    if lines:
        seg = lines[-1].split("<answer>")[0]
        for sep in (":", "=", " is ", " be "):
            if sep in seg: seg = seg.rsplit(sep, 1)[-1]
        return single_value(seg)
    return None
RULES = {"first": lambda t: unified(t, "first"), "last": lambda t: unified(t, "last"), "extended": extended}
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
def bh(pv):
    m = len(pv); idx = sorted(range(m), key=lambda i: pv[i]); adj = [0.0] * m; prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = idx[rank]; prev = min(prev, pv[i] * m / (rank + 1)); adj[i] = prev
    return adj

src = {}
for l in open(PAIRS):
    if l.strip():
        r = json.loads(l); src[r["key"]] = r["q"].strip()
data = defaultdict(list)   # (rule, fmt, model, pert) -> list of (o_ans, p_ans, gold, source)
for full, short in MODELS.items():
    for l in open(f"{D}/full_{full}.jsonl"):
        if not l.strip(): continue
        r = json.loads(l)
        for rule, f in RULES.items():
            data[(rule, r["format"], short, r["perturbation_type"])].append(
                (f(r["original_generation"]), f(r["perturbed_generation"]), r["gold_answer"], src.get(r["key"], r["key"])))
def cell(rows):
    N = len(rows); s = [x for x in rows if x[0] is not None and x[1] is not None]; n = len(s)
    SC = sum(o == g and p == g for o, p, g, _ in s); H = sum(o == g and p != g for o, p, g, _ in s)
    R = sum(o != g and p == g for o, p, g, _ in s); W = sum(o != g and p != g and o != p for o, p, g, _ in s)
    return dict(N=N, n=n, cov=100 * n / max(1, N), H=H, R=R, W=W, flip=100 * (H + R + W) / max(1, n),
                d=100 * (R - H) / max(1, n), p=mcn(H, R))
for rule in RULES:
    print(f"\n==================== rule: {rule}" + ("  (PRIMARY)" if rule == "first" else "  (sensitivity)"))
    res = {}
    for fmt in ("raw", "chat"):
        cells = [(m, p, cell(data[(rule, fmt, m, p)])) for m in MODELS.values() for p in PTS]
        for (m, p, c), a in zip(cells, bh([c["p"] for _, _, c in cells])): c["pf"] = a; res[(fmt, m, p)] = c
    print(f"{'cell':32} | {'raw cov':>7}{'flip':>6}{'Delta':>7}{'pFDR':>7} | {'chat cov':>8}{'flip':>6}{'Delta':>7}{'pFDR':>7}")
    for m in MODELS.values():
        for p in PTS:
            a, b = res[("raw", m, p)], res[("chat", m, p)]
            st = lambda c: "*" if c["pf"] < 0.05 else " "
            print(f"{m+' / '+p:32} | {a['cov']:7.1f}{a['flip']:6.1f}{a['d']:+7.1f}{a['pf']:7.3f}{st(a)}| {b['cov']:8.1f}{b['flip']:6.1f}{b['d']:+7.1f}{b['pf']:7.3f}{st(b)}")
    for fmt in ("raw", "chat"):
        sig = [f"{m}/{p} {res[(fmt, m, p)]['d']:+.1f}" for m in MODELS.values() for p in PTS if res[(fmt, m, p)]["pf"] < 0.05]
        print(f"  significant cells ({fmt}): {len(sig)}  " + "; ".join(sig))
    for fmt in ("raw", "chat"):
        ch = [(o == g and p != g, o != g and p == g, o != g and p != g and o != p, s)
              for m in MODELS.values() for pt in PTS for o, p, g, s in data[(rule, fmt, m, pt)]
              if o is not None and p is not None and o != p]
        tot = len(ch); H = sum(x[0] for x in ch); R = sum(x[1] for x in ch); W = sum(x[2] for x in ch)
        by = defaultdict(list)
        for x in ch: by[x[3]].append(x)
        keys = list(by); rg = random.Random(0); bs = []
        for _ in range(2000):
            samp = [x for k in (rg.choice(keys) for _ in keys) for x in by[k]]
            bs.append(100 * sum(x[0] for x in samp) / max(1, len(samp)))
        bs.sort()
        print(f"  pooled changes ({fmt}): {tot}  Hurt {100*H/max(1,tot):.1f}% [{bs[50]:.1f}, {bs[1949]:.1f}]  "
              f"Repair {100*R/max(1,tot):.1f}%  W2W {100*W/max(1,tot):.1f}%")
    for fmt in ("raw", "chat"):
        line = []
        for m in MODELS.values():
            c = cell(data[(rule, fmt, m, "none")]); line.append(f"{m} change {c['flip']:.1f}% (cov {c['cov']:.1f}%)")
        print(f"  identity control ({fmt}): " + "; ".join(line))
