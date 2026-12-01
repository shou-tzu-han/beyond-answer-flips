# WHY: Reordering can change a problem's meaning. The paper therefore repeats the reordering result on the 1,006 pairs
#      that the manual audit judged meaning-preserving. This does the same for the new API model, so the claim
#      "the reordering effect appears again" is held to the paper's own standard.
# PROCESS: read the saved calls and data/reorder_validity_full.csv (label Y = preserved, N = not, U = uncertain);
#          pair each reordered problem with its original; same extractor and same four states as run_api_model.py;
#          report all pairs, then Y only, then N+U only. `selftest` does the same from scored_export.csv for the
#          paper's models and must print -4.2 (Llama-3-8B) and -4.8 (Qwen2.5-7B) on the Y pairs.
# RESULT: one line per subset: pairs, scorable pairs, Hurt %, Repair %, Ddir (Repair minus Hurt), exact McNemar p,
#         and the full-sample bounds. The Y line is the one to quote.
import csv, json, sys
from run_api_model import unified, norm, mcn
def line(name, rows):
    N = len(rows); sc = [r for r in rows if r["o_rob"] and r["p_rob"]]; n = len(sc)
    if not n: print(f"{name:28} N={N} no scorable pairs"); return
    H = sum(r["oc"] and not r["pc"] for r in sc); R = sum(not r["oc"] and r["pc"] for r in sc); lo = hi = 0
    for r in rows:
        if r["o_rob"] and r["p_rob"]: v = int(r["pc"]) - int(r["oc"]); lo += v; hi += v
        elif r["o_rob"]: lo -= int(r["oc"]); hi += int(not r["oc"])
        elif r["p_rob"]: lo -= int(not r["pc"]); hi += int(r["pc"])
        else: lo -= 1; hi += 1
    print(f"{name:28} N={N:5} n={n:5} Hurt={100*H/n:4.1f} Rep={100*R/n:4.1f} Ddir={100*(R-H)/n:+5.1f} p={mcn(H, R):.4f} "
          f"(H={H}, R={R}) bounds=[{100*lo/N:+.1f}, {100*hi/N:+.1f}]")
def show(title, rows, lab):
    print(f"\n{title}")
    for r in rows:
        r["oc"] = r["o_rob"] and r["oa"] is not None and r["oa"] == r["gold"]
        r["pc"] = r["p_rob"] and r["pa"] is not None and r["pa"] == r["gold"]
    missing = sum(r["id"] not in lab for r in rows)
    if missing: print(f"WARNING: {missing} pairs have no validity label")
    line("all reordering pairs", rows)
    line("meaning-preserving (Y)", [r for r in rows if lab.get(r["id"]) == "Y"])
    line("not preserved or uncertain", [r for r in rows if lab.get(r["id"]) in ("N", "U")])
lab = {r["id"]: r["label"] for r in csv.DictReader(open(sys.argv[2]))}
if sys.argv[1] == "selftest":
    for m in ["Meta-Llama-3-8B-Instruct", "Qwen2.5-7B-Instruct"]:
        rows = [{"id": r["pair_id"], "oa": r["o_ans"] or None, "pa": r["p_ans"] or None, "gold": r["o_gold"],
                 "o_rob": r["o_robust"] == "1", "p_rob": r["p_robust"] == "1"}
                for r in csv.DictReader(open(sys.argv[3])) if r["dataset"] == "GSM8K" and r["model"] == m and r["pert"] == "sentence_reorder_light"]
        show(f"SELFTEST {m} (paper: all -6.1 / -6.0, Y only -4.2 / -4.8)", rows, lab)
else:
    R = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    orig = {r["qh"]: unified(r["text"]) for r in R if r["kind"] == "orig"}; rows = []
    for r in R:
        if r["kind"] == "pert" and r["pert"] == "sentence_reorder_light" and r["qh"] in orig:
            (oa, _, orb), (pa, _, prb) = orig[r["qh"]], unified(r["text"])
            rows.append({"id": r["key"].split("|")[2], "oa": oa, "pa": pa, "gold": norm(r["gold"]), "o_rob": orb, "p_rob": prb})
    show(f"{R[0]['model']}: sentence_reorder_light", rows, lab)
