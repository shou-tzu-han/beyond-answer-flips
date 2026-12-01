# WHY: Reviewers ask whether excluding unreadable outputs biases the result. The paper bounds this for GSM8K
#      (Table 20) but not for SVAMP. This checks the SVAMP bounds quoted in the general response.
# PROCESS: read data/scored_export.csv; for each pair, an unreadable side may be correct or wrong; take the lowest and
#          highest possible (R - H) over all pairs, divided by the full number of pairs N (same rule as Table 20).
#          First print two GSM8K cells as a check against Table 20, then all 15 SVAMP cells.
# RESULT: check lines must show [-7.8, -3.9] and [-7.2, -4.3] (Table 20). SVAMP reorder: Llama [-8.9, -4.0],
#         Qwen [-6.6, -3.6]; every Mistral cell has a negative low end and a positive high end.
import csv, sys, collections
by = collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    r["ok_o"] = r["o_robust"] == "1"; r["ok_p"] = r["p_robust"] == "1"
    r["oc"] = r["ok_o"] and r["o_ans"] == r["o_gold"] and r["o_ans"] != ""
    r["pc"] = r["ok_p"] and r["p_ans"] == r["p_gold"] and r["p_ans"] != ""
    by[(r["dataset"], r["model"], r["pert"])].append(r)
def bounds(rows):
    lo = hi = 0
    for r in rows:
        if r["ok_o"] and r["ok_p"]: v = int(r["pc"]) - int(r["oc"]); lo += v; hi += v
        elif r["ok_o"]: lo -= int(r["oc"]); hi += int(not r["oc"])       # perturbed side unreadable
        elif r["ok_p"]: lo -= int(not r["pc"]); hi += int(r["pc"])       # original side unreadable
        else: lo -= 1; hi += 1                                           # both unreadable
    return 100 * lo / len(rows), 100 * hi / len(rows)
M = ["Meta-Llama-3-8B-Instruct", "Qwen2.5-7B-Instruct", "Mistral-7B-Instruct-v0.2"]
P = ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
for m in M[:2]:
    l, h = bounds(by[("GSM8K", m, "sentence_reorder_light")]); print(f"check GSM8K {m[:5]} reorder [{l:+.1f}, {h:+.1f}]")
for m in M:
    for p in P:
        rows = by[("SVAMP", m, p)]; l, h = bounds(rows)
        print(f"SVAMP {m[:5]} {p:24} N={len(rows):4} [{l:+.1f}, {h:+.1f}]")
