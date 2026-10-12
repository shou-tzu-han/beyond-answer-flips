# WHY: Two printed facts need a cause before any Qwen3 number goes into the paper.
#      (1) sentence_reorder_light is the only hurt-dominant Qwen3 cell (Hurt 2.4-2.5% vs Repair 0.1%).
#          The paper's full audit found 38 reorderings that CHANGE the problem; a model that answers the
#          changed problem correctly is scored as Hurt. If the Qwen3 Hurt pairs are mostly those 38, the
#          effect is a validity artifact, not fragility.
#      (2) cap hits on the reorder perturbed side are 8.8% vs 4.8% on the original side. Pairs with a cap
#          hit are unscorable and dropped, so if the perturbed side runs out of budget where the original
#          side was correct, that harm is hidden by the scorable-pair rule.
# PROCESS: 1) join qwen3_full.jsonl reorder pairs with data/reorder_validity_full.csv by pair id
#             (labels Y preserved / N not preserved / U uncertain);
#          2) per label and per scoring (A, B): scorable n, Hurt, Repair, net, exact McNemar p;
#          3) for every perturbation type: pairs where the original side is correct and the perturbed side
#             hit the cap ("hidden Hurt"), and the reverse ("hidden Repair"), with the reorder split by label;
#          4) list the reorder Hurt pairs under B (id, label, gold, answers) for reading.
# RESULT: three printed blocks. How to read:
#         - block 1: if the Y row still shows Hurt clearly above Repair with p < 0.05, the reorder effect is
#           real for Qwen3 (as for Llama and Qwen2.5); if Hurt sits mainly in N/U, it is a validity artifact;
#         - block 2: if hidden Hurt is much larger than hidden Repair for reorder, the scorable-pair rule
#           understates Qwen3's reorder harm, and the paper must say so;
#         - block 3: the actual pairs, to read before naming a cause.
#
# DRY-RUN NOTES (verified vs assumed):
#   verified: reorder_validity_full.csv has columns id, gold, ..., label with 1,006 Y / 38 N / 22 U, and its
#             ids equal the reorder pair ids in gsm8k_extra_perturbed.jsonl (both start at 2, 1,066 rows);
#             qwen3 fields (key, perturbation_type, gold_answer, *_answer, *_answer_B, *_finish_reason)
#             match full_qwen3.py; McNemar copied from analysis/unified_extraction.py; ran here on a
#             synthetic file built from the real pair list.
#   assumed:  none beyond the saved file being complete (7,053 pairs, confirmed by the scoring run).
import json, sys, csv, collections
from math import comb
QF, REPO = sys.argv[1], sys.argv[2]
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n))
rows = [json.loads(l) for l in open(QF) if l.strip()]
lab = {r["id"]: r["label"] for r in csv.DictReader(open(f"{REPO}/data/reorder_validity_full.csv"))}
ro = [r for r in rows if r["perturbation_type"] == "sentence_reorder_light"]
for r in ro: r["_lab"] = lab.get(r["pair_id"], "?")
print(f"reorder pairs: {len(ro)}  labels: {dict(collections.Counter(r['_lab'] for r in ro))}")

print("\n=== 1) sentence_reorder_light by validity label ===")
for name, sfx in (("A", ""), ("B", "_B")):
    for L in ["Y", "N", "U", "all"]:
        rs = [r for r in ro if L == "all" or r["_lab"] == L]
        sc = [(r["original_answer" + sfx] == r["gold_answer"], r["perturbed_answer" + sfx] == r["gold_answer"]) for r in rs
              if r["original_answer" + sfx] is not None and r["perturbed_answer" + sfx] is not None]
        n = len(sc); H = sum(o and not p for o, p in sc); R = sum(p and not o for o, p in sc)
        print(f"  {name} {L:3} pairs {len(rs):5}  scorable {n:5}  Hurt {H:3}  Repair {R:3}  "
              f"net {100*(R-H)/max(1,n):+5.1f}  p {mcn(H,R):.4f}")

print("\n=== 2) hidden transitions: one side hit the 4,096 cap (pair dropped as unscorable) ===")
def hidden(rs):
    hh = sum(r["original_answer_B"] == r["gold_answer"] and r["perturbed_finish_reason"] == "length" for r in rs)
    hr = sum(r["perturbed_answer_B"] == r["gold_answer"] and r["original_finish_reason"] == "length" for r in rs)
    return hh, hr
for t in ["none", "name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]:
    hh, hr = hidden([r for r in rows if r["perturbation_type"] == t])
    print(f"  {t:24} original correct, perturbed capped {hh:4}   original capped, perturbed correct {hr:4}")
for L in ["Y", "N", "U"]:
    hh, hr = hidden([r for r in ro if r["_lab"] == L])
    print(f"    reorder label {L}: {hh:4} / {hr:4}")

print("\n=== 3) reorder Hurt pairs under B (original correct, perturbed wrong) ===")
for r in ro:
    if r["original_answer_B"] == r["gold_answer"] and r["perturbed_answer_B"] not in (None, r["gold_answer"]):
        print(f"  id {r['pair_id']:>5}  label {r['_lab']}  gold {r['gold_answer']:>8}  perturbed answer {r['perturbed_answer_B']}")
