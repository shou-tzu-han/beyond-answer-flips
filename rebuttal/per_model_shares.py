# WHY: A reviewer asks how the Hurt/Repair/W2W shares look for a higher-accuracy model.
# PROCESS: read scored_export.csv; same state definitions as analysis/recompute_stats.py (scorable = both sides robust);
#          count answer changes per model on the five GSM8K perturbations; first reproduce the paper's pooled 31.4/25.2/43.4.
# RESULT: one line per model: accuracy among scorable originals, number of changes, shares of Hurt/Repair/W2W.
import csv, sys, collections
rows=[r for r in csv.DictReader(open(sys.argv[1])) if r["dataset"]=="GSM8K" and r["pert"]!="none"]
def st(r):
    orb,prb=r["o_robust"]=="1",r["p_robust"]=="1"
    if not(orb and prb): return None
    oc=r["o_ans"]==r["o_gold"] and r["o_ans"]!=""; pc=r["p_ans"]==r["p_gold"] and r["p_ans"]!=""
    if oc and not pc: return "H"
    if pc and not oc: return "R"
    if not oc and not pc and r["o_ans"]!=r["p_ans"]: return "W"
    return "S"
def shares(rs):
    c=collections.Counter(st(r) for r in rs); T=c["H"]+c["R"]+c["W"]
    return T,[100*c[k]/T for k in "HRW"]
main=["Meta-Llama-3-8B-Instruct","Qwen2.5-7B-Instruct","Mistral-7B-Instruct-v0.2"]
T,s=shares([r for r in rows if r["model"] in main]); print("pooled 3 main models: changes",T,"H/R/W = %.1f / %.1f / %.1f"%tuple(s))
for m in main+["Qwen2.5-32B-Instruct-GPTQ"]:
    rs=[r for r in rows if r["model"]==m]; sc=[r for r in rs if r["o_robust"]=="1"]
    acc=100*sum(r["o_ans"]==r["o_gold"] and r["o_ans"]!="" for r in sc)/len(sc)
    T,s=shares(rs); print(f"{m:30} acc_scorable_orig={acc:.1f} changes={T} H/R/W = {s[0]:.1f} / {s[1]:.1f} / {s[2]:.1f}")
