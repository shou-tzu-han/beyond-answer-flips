# WHY: The main results use scorable pairs only. A reviewer asks whether excluding unreadable pairs could
#      hide or reverse a degradation on the full sample. This script bounds the full-sample paired effect
#      Delta = (Repair - Hurt) / N over every possible outcome of the unreadable sides.
# PROCESS: for each (dataset, model, perturbation) cell in data/scored_export.csv (same correctness rule as
#          analysis/recompute_stats.py):
#          1) both sides readable: count Hurt and Repair as in the paper;
#          2) one side unreadable: keep the known side and take the extreme for the unknown side only:
#             original correct, perturbed unknown   -> worst case Hurt,   best case Stable-Correct
#             original wrong,   perturbed unknown   -> worst case Stable-Wrong, best case Repair
#             original unknown, perturbed correct   -> worst case Stable-Correct, best case Repair
#             original unknown, perturbed wrong     -> worst case Hurt,   best case Stable-Wrong
#          3) both sides unreadable: worst case Hurt, best case Repair;
#          4) lower bound = (R - H - worst-case added Hurt) / N; upper bound = (R + best-case added Repair - H) / N;
#          5) direction is "fixed" when both bounds have the same sign as the scorable-subset effect;
#          6) repeat the GSM8K reordering cells on the 1,006 pairs judged meaning-preserving
#             (data/reorder_validity_full.csv, label Y, joined on pair id), so missing outputs and
#             perturbation validity are handled together;
#          7) repeat for GSM-Plus at 512 tokens (data/gsmplus), reading answers with the unified extractor
#             copied from analysis/gsmplus_stats.py; scorable effects must reproduce Table 4.
# RESULT: one line per cell, e.g.
#           Llama / name_swap   N 1067 cov 99.1  missing o-only 3 p-only 4 both 2  Delta_scorable -0.4  bounds [-1.2, +0.5]  direction not fixed
#         How to read: the bounds are where the full-sample effect must lie whatever the unreadable outputs
#         were. A bound that does not cross zero means the direction holds for every possible outcome; this
#         is a robustness statement, not a significance test. A bound that crosses zero means unknown
#         outcomes could change the direction, not that the effect is absent.
# DRY-RUN NOTES (verified vs assumed):
#   verified: correctness rule (o_robust and o_ans == o_gold) and scorability (o_robust) are copied from
#             analysis/recompute_stats.py, so Delta_scorable reproduces Table 2.
#             The Y-subset scorable effects must reproduce the paper's -4.2 (Llama) and -4.8 (Qwen).
#   assumed:  nothing about the unreadable outputs; the bounds use only their possible outcomes.
import csv, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = list(csv.DictReader(open(ROOT / "data/scored_export.csv")))
MAIN = {"Meta-Llama-3-8B-Instruct": "Llama", "Qwen2.5-7B-Instruct": "Qwen", "Mistral-7B-Instruct-v0.2": "Mistral"}
PTS = ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
def side(r, s):
    if r[f"{s}_robust"] != "1": return None
    return r[f"{s}_ans"] == r[f"{s}_gold"] and r[f"{s}_ans"] != ""
by = collections.defaultdict(list)
for r in R: by[(r["dataset"], r["model"], r["pert"])].append(r)
def cell(rows):
    N = len(rows); H = Rp = n = addH = addR = mo = mp = mb = 0
    for r in rows:
        o, p = side(r, "o"), side(r, "p")
        if o is not None and p is not None:
            n += 1; H += o and not p; Rp += (not o) and p
        elif o is None and p is None: mb += 1; addH += 1; addR += 1
        elif p is None:
            mp += 1
            if o: addH += 1
            else: addR += 1
        else:
            mo += 1
            if p: addR += 1
            else: addH += 1
    d = 100 * (Rp - H) / max(1, n); lo = 100 * (Rp - H - addH) / N; hi = 100 * (Rp + addR - H) / N
    fixed = (lo > 0 and hi > 0 and d > 0) or (lo < 0 and hi < 0 and d < 0)
    return N, 100 * n / N, mo, mp, mb, d, lo, hi, fixed
for ds, pts in (("GSM8K", PTS), ("GSM-Symbolic", ["symbolic_variant"])):
    print(f"\n== {ds}")
    for m, short in MAIN.items():
        for p in pts:
            rows = by[(ds, m, p)]
            if not rows: continue
            N, cov, mo, mp, mb, d, lo, hi, fixed = cell(rows)
            print(f"{short:7} / {p:22} N {N:5} cov {cov:5.1f}  missing o-only {mo:3} p-only {mp:3} both {mb:3}  "
                  f"Delta_scorable {d:+5.1f}  bounds [{lo:+5.1f}, {hi:+5.1f}]  {'direction fixed' if fixed else 'direction not fixed'}")

Y = {r["id"] for r in csv.DictReader(open(ROOT / "data/reorder_validity_full.csv")) if r["label"] == "Y"}
print(f"\n== GSM8K reordering, pairs judged meaning-preserving ({len(Y)})")
for m, short in MAIN.items():
    rows = [r for r in by[("GSM8K", m, "sentence_reorder_light")] if r["pair_id"] in Y]
    N, cov, mo, mp, mb, d, lo, hi, fixed = cell(rows)
    print(f"{short:7} / reorder (Y)            N {N:5} cov {cov:5.1f}  missing o-only {mo:3} p-only {mp:3} both {mb:3}  "
          f"Delta_scorable {d:+5.1f}  bounds [{lo:+5.1f}, {hi:+5.1f}]  {'direction fixed' if fixed else 'direction not fixed'}")

import json, re
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except ValueError: return t or None
def unified(t):
    t = t or ""
    if "####" in t:
        m = HASH.findall(t)
        if m: return norm(m[-1]), True
        tail = t.rsplit("####", 1)[-1]; fm = FB.search(tail) or FB.search(t)
        return (norm(fm.group(1)), True) if fm else (None, False)
    fm = FB.search(t)
    return (norm(fm.group(1)), True) if fm else (None, False)
print("\n== GSM-Plus, 512 tokens")
for m, short in MAIN.items():
    rows = [json.loads(l) for l in open(ROOT / f"data/gsmplus/regen_{m}_gsmplus_b512.jsonl")]
    for pt in ("problem_understanding", "distraction_insertion"):
        conv = []
        for r in rows:
            if r["perturbation_type"] != pt: continue
            g = norm(r["gold_answer"]); oa, ok1 = unified(r["original_generation"]); pa, ok2 = unified(r["perturbed_generation"])
            conv.append({"o_robust": "1" if ok1 else "0", "p_robust": "1" if ok2 else "0",
                         "o_ans": oa or "", "p_ans": pa or "", "o_gold": g, "p_gold": g})
        N, cov, mo, mp, mb, d, lo, hi, fixed = cell(conv)
        print(f"{short:7} / {pt:22} N {N:5} cov {cov:5.1f}  missing o-only {mo:3} p-only {mp:3} both {mb:3}  "
              f"Delta_scorable {d:+5.1f}  bounds [{lo:+5.1f}, {hi:+5.1f}]  {'direction fixed' if fixed else 'direction not fixed'}")
