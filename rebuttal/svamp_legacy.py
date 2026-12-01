# WHY: A reviewer asks for a scored-as-wrong vs excluded comparison; the paper has it for GSM8K (Table 6) but not SVAMP.
# PROCESS: same definitions as analysis/recompute_stats.py (unified, scorable pairs) and analysis/recompute_legacy.py
#          (legacy: side without marker scored wrong); first reproduce one GSM8K legacy cell as a check, then SVAMP per cell
#          and per model (pooled over 5 perturbations), McNemar exact, BH over the 15 SVAMP cells and over the 3 models.
# RESULT: per SVAMP cell: Ddir and pFDR under both rules; the paper's SVAMP Table 8/9 must be reproduced on the unified side.
import csv, sys, collections
from math import comb
R=list(csv.DictReader(open(sys.argv[1])))
for r in R:
    for k in ["o_strict","p_strict","o_robust","p_robust"]: r[k]=r[k]=="1"
    r["oc"]=r["o_robust"] and r["o_ans"]==r["o_gold"] and r["o_ans"]!=""
    r["pc"]=r["p_robust"] and r["p_ans"]==r["p_gold"] and r["p_ans"]!=""
def mcn(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
def bh(p):
    m=len(p); o=sorted(range(m),key=lambda i:p[i]); a=[0]*m; prev=1
    for rank,i in reversed(list(enumerate(o,1))): prev=min(prev,p[i]*m/rank); a[i]=prev
    return a
def uni(rows):
    s=[r for r in rows if r["o_robust"] and r["p_robust"]]; n=len(s)
    H=sum(r["oc"] and not r["pc"] for r in s); Rp=sum((not r["oc"]) and r["pc"] for r in s)
    return n,H,Rp
def leg(rows):
    N=len(rows); H=sum((r["o_strict"] and r["oc"]) and not (r["p_strict"] and r["pc"]) for r in rows)
    Rp=sum((not (r["o_strict"] and r["oc"])) and (r["p_strict"] and r["pc"]) for r in rows); return N,H,Rp
by=collections.defaultdict(list)
for r in R: by[(r["dataset"],r["model"],r["pert"])].append(r)
M=["Meta-Llama-3-8B-Instruct","Qwen2.5-7B-Instruct","Mistral-7B-Instruct-v0.2"]
P=["name_swap","number_paraphrase","irrelevant_context","question_prefix","sentence_reorder_light"]
N,H,Rp=leg(by[("GSM8K",M[0],"sentence_reorder_light")]); print(f"check GSM8K Llama reorder legacy Ddir={100*(Rp-H)/N:+.1f}")
n,H,Rp=uni(by[("GSM8K",M[0],"sentence_reorder_light")]); print(f"check GSM8K Llama reorder unified Ddir={100*(Rp-H)/n:+.1f} (paper -6.1)")
for name,f in [("unified",uni),("legacy",leg)]:
    cells=[(m,p,*f(by[("SVAMP",m,p)])) for m in M for p in P]
    adj=bh([mcn(h,r) for _,_,_,h,r in cells])
    print(f"== SVAMP {name}, per cell")
    for (m,p,n,h,r),a in zip(cells,adj): print(f"  {m[:5]} {p:24} n={n:4} Ddir={100*(r-h)/n:+5.1f} pFDR={a:.3f}{' *' if a<0.05 else ''}")
    mods=[(m,*[sum(x) for x in zip(*[f(by[("SVAMP",m,p)]) for p in P])]) for m in M]
    adj=bh([mcn(h,r) for _,_,h,r in mods])
    for (m,n,h,r),a in zip(mods,adj): print(f"  MODEL {m[:7]} n={n} Ddir={100*(r-h)/n:+5.1f} pFDR={a:.3f}{' *' if a<0.05 else ''}")
