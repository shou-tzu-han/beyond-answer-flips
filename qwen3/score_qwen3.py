# WHY: Turn the saved Qwen3-8B generations into the same four-state numbers the paper reports for the
#      three 2024-era models, and run the artifact checks BEFORE any number goes into the paper.
#      No GPU: it only reads the saved file.
# PROCESS: 1) read qwen3_full.jsonl (one line per pair; answers already extracted by full_qwen3.py:
#             *_answer = scoring A, the paper's unified rule; *_answer_B = A plus \boxed{N});
#          2) for each perturbation type and each scoring: keep pairs where both sides have an answer
#             (the paper's "scorable pairs"), count SC / SW / Hurt / Repair, net = (Repair - Hurt) / n,
#             exact McNemar p on Hurt vs Repair, Benjamini-Hochberg over the 5 types;
#          3) print the same table for the three paper models from data/scored_export.csv, so the rows
#             can be compared directly (BH there over each model's 5 types, same as for Qwen3);
#          4) checks: (a) A vs B side by side; (b) cap hits by type and side; (c) identity control
#             ("none" pairs, same question on both sides): how often the answer changes.
# RESULT: three blocks of printed tables (shape shown in the expected output). How to read:
#         - check (a): if Hurt and Repair rates under A and B differ by more than about 1 point,
#           the \boxed rule changes the conclusion and both must be reported;
#         - check (b): cap hits concentrated in one type mean that type loses its hardest pairs;
#         - check (c): answer-change rate on "none" pairs is the noise floor from batching; Hurt/Repair
#           on real perturbations must be read against it.
#
# DRY-RUN NOTES (verified vs assumed):
#   verified: scored_export.csv columns (dataset, model, pert, o_robust, p_robust, o_ans, p_ans, o_gold,
#             p_gold) reproduce the paper's Appendix I counts for Qwen2.5 (name_swap + number_paraphrase,
#             scorable: SC 1735, Hurt 70, Repair 48, SW 136); McNemar and BH copied from
#             analysis/unified_extraction.py; qwen3 field names match full_qwen3.py; the script ran here on
#             a synthetic qwen3 file built from the real pair list.
#   assumed:  the paper's BH family for GSM8K is all 15 model x type cells; here it is per model (5 cells),
#             which is stricter per cell only when fewer cells are significant. If a Qwen3 cell is close
#             to 0.05 this choice matters and must be stated.
import json, sys, csv, collections
from math import comb

QF, REPO = sys.argv[1], sys.argv[2]
TYPES = ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n))
def bh(pv):
    m = len(pv); idx = sorted(range(m), key=lambda i: pv[i]); adj = [0.0] * m; prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = idx[rank]; prev = min(prev, pv[i] * m / (rank + 1)); adj[i] = prev
    return adj

def table(title, cells):
    """cells: list of (label, N_all, list of (orig_correct, pert_correct, answer_changed)) over scorable pairs."""
    print(f"\n{title}")
    print(f"{'cell':34}{'N':>6}{'scor%':>7}{'n':>6}{'SC%':>6}{'SW%':>6}{'Hurt%':>7}{'Rep%':>6}{'net':>7}{'chg%':>6}{'p':>8}{'pBH':>7}")
    pv = [mcn(sum(o and not p for o, p, _ in r), sum(p and not o for o, p, _ in r)) for _, _, r in cells]
    for (lab, N, r), p, pa in zip(cells, pv, bh(pv)):
        n = len(r)
        if n == 0: print(f"{lab:34}{N:6}   no scorable pairs"); continue
        SC = sum(o and p_ for o, p_, _ in r); SW = sum((not o) and (not p_) for o, p_, _ in r)
        H = sum(o and not p_ for o, p_, _ in r); R = sum(p_ and not o for o, p_, _ in r); ch = sum(c for *_, c in r)
        print(f"{lab:34}{N:6}{100*n/N:7.1f}{n:6}{100*SC/n:6.1f}{100*SW/n:6.1f}{100*H/n:7.1f}{100*R/n:6.1f}"
              f"{100*(R-H)/n:+7.1f}{100*ch/n:6.1f}{p:8.4f}{pa:7.3f}{' *' if pa < 0.05 else ''}")

# 1) Qwen3
rows = [json.loads(l) for l in open(QF) if l.strip()]
print(f"Qwen3 file: {len(rows)} pairs")
import statistics
ntok = [r[f"{s}_n_tokens"] for r in rows for s in ("original", "perturbed")]
ncap = sum(r[f"{s}_finish_reason"] == "length" for r in rows for s in ("original", "perturbed"))
print(f"generations: {len(ntok)}  length median {statistics.median(ntok):.0f} tokens  reached budget {ncap} ({100*ncap/len(ntok):.1f}%)")
def q3(rs, sfx):
    out = []
    for r in rs:
        oa, pa, g = r["original_answer" + sfx], r["perturbed_answer" + sfx], r["gold_answer"]
        if oa is None or pa is None: continue
        out.append((oa == g, pa == g, oa != pa))
    return out
for name, sfx in (("A = paper's unified rule", ""), ("B = unified rule + \\boxed{N}", "_B")):
    table(f"=== Qwen3-8B (thinking), scoring {name} ===",
          [(t, sum(r["perturbation_type"] == t for r in rows), q3([r for r in rows if r["perturbation_type"] == t], sfx))
           for t in TYPES])

# 2) paper models, from the scored export
ex = [x for x in csv.DictReader(open(f"{REPO}/data/scored_export.csv")) if x["dataset"] == "GSM8K"]
for m in ["Qwen2.5-7B-Instruct", "Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.2"]:
    cells = []
    for t in TYPES:
        xs = [x for x in ex if x["model"] == m and x["pert"] == t]
        sc = [(x["o_ans"] == x["o_gold"], x["p_ans"] == x["p_gold"], x["o_ans"] != x["p_ans"])
              for x in xs if x["o_robust"] == "1" and x["p_robust"] == "1"]
        cells.append((t, len(xs), sc))
    table(f"=== {m} (paper, 512 tokens, unified rule) ===", cells)

# 3) checks
print("\n=== Check (a): A vs B, Hurt% / Repair% on scorable pairs ===")
for t in TYPES:
    rs = [r for r in rows if r["perturbation_type"] == t]; s = []
    for sfx in ("", "_B"):
        x = q3(rs, sfx); n = max(1, len(x))
        s.append(f"n={len(x):5} Hurt {100*sum(o and not p for o,p,_ in x)/n:4.1f} Rep {100*sum(p and not o for o,p,_ in x)/n:4.1f}")
    print(f"  {t:24} A: {s[0]}   B: {s[1]}")
print("\n=== Check (b): cap hits (finish_reason == length), by type and side ===")
for t in ["none"] + TYPES:
    rs = [r for r in rows if r["perturbation_type"] == t]; N = max(1, len(rs))
    co = sum(r["original_finish_reason"] == "length" for r in rs); cp = sum(r["perturbed_finish_reason"] == "length" for r in rs)
    print(f"  {t:24} pairs {len(rs):5}  original {co:4} ({100*co/N:4.1f}%)  perturbed {cp:4} ({100*cp/N:4.1f}%)")
print("\n=== Check (c): identity control ('none' pairs, same question on both sides) ===")
rs = [r for r in rows if r["perturbation_type"] == "none"]
for name, sfx in (("A", ""), ("B", "_B")):
    x = q3(rs, sfx); n = max(1, len(x))
    print(f"  {name}: scorable {len(x)}/{len(rs)}  answer changed {sum(c for *_, c in x)} ({100*sum(c for *_, c in x)/n:.1f}%)  "
          f"Hurt {sum(o and not p for o,p,_ in x)}  Repair {sum(p and not o for o,p,_ in x)}  "
          f"accuracy (original side) {100*sum(o for o,_,_ in x)/n:.1f}%")
