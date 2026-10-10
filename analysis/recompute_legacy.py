# WHY: the paper also reports the legacy full-sample decomposition and a marker-only subset
# PROCESS: legacy = marker-less side scored wrong, answer None; flip = o_ans != p_ans;
#          marker-only = both sides emit '####' (strict)
# RESULT: per-cell tables + pooled legacy shares + Table-1 512 row. Run: python analysis/recompute_legacy.py
import csv, collections
from math import comb
from pathlib import Path
exec(open(Path(__file__).resolve().parent/"recompute_stats.py").read().split("MAIN=")[0])  # reuse loaders/helpers
MAIN=["Meta-Llama-3-8B-Instruct","Qwen2.5-7B-Instruct","Mistral-7B-Instruct-v0.2"]
PTS=["name_swap","number_paraphrase","irrelevant_context","question_prefix","sentence_reorder_light"]
by=collections.defaultdict(list)
for r in R: by[(r["dataset"],r["model"],r["pert"])].append(r)
def legacy(rows):
    N=len(rows); oc=[r["o_strict"] and r["oc"] for r in rows]; pc=[r["p_strict"] and r["pc"] for r in rows]
    oa=[r["o_ans"] if r["o_strict"] else None for r in rows]; pa=[r["p_ans"] if r["p_strict"] else None for r in rows]
    H=sum(a and not b for a,b in zip(oc,pc)); Rp=sum((not a) and b for a,b in zip(oc,pc))
    W=sum((not a) and (not b) and x!=y for a,b,x,y in zip(oc,pc,oa,pa)); F=sum(x!=y for x,y in zip(oa,pa))
    return dict(N=N,raw=100*F/N,H=100*H/N,R=100*Rp/N,W=100*W/N,Hs=100*H/max(1,F),Rs=100*Rp/max(1,F),Ws=100*W/max(1,F),p=mcn(H,Rp),h=H,r=Rp)
print("== Legacy full-sample (marker-less scored wrong) per cell: raw flip, H, R, W2W (% of pairs), shares of changes, McNemar")
pv=[];rows_=[]
for m in MAIN:
    for p in PTS:
        c=legacy(by[("GSM8K",m,p)]); rows_.append((m[:5],p,c)); pv.append(c["p"])
for (m,p,c),a in zip(rows_,bh(pv)):
    print(f"  {m} {p:24} N={c['N']:4} raw={c['raw']:5.1f} H={c['H']:4.1f} R={c['R']:4.1f} W={c['W']:4.1f} | shares H={c['Hs']:4.1f} R={c['Rs']:4.1f} W={c['Ws']:4.1f} | Ddir={c['R']-c['H']:+5.1f} p={c['p']:.4f} pFDR={a:.3f}{' *' if a<0.05 else ''}")
tot=collections.Counter()
for m in MAIN:
    for p in PTS:
        c=legacy(by[("GSM8K",m,p)]); tot["H"]+=c["h"]; tot["R"]+=c["r"]; tot["W"]+=round(c["W"]*c["N"]/100)
T=sum(tot.values()); print(f"  pooled legacy shares: H={100*tot['H']/T:.1f} R={100*tot['R']/T:.1f} W={100*tot['W']/T:.1f} (n_changes={T})")
print("\n== Marker-only subset per cell")
pv=[];rows_=[]
for m in MAIN:
    for p in PTS:
        s=[r for r in by[("GSM8K",m,p)] if r["o_strict"] and r["p_strict"]]; n=len(s)
        H=sum(r["oc"] and not r["pc"] for r in s); Rp=sum((not r["oc"]) and r["pc"] for r in s)
        rows_.append((m[:5],p,n,H,Rp)); pv.append(mcn(H,Rp))
for (m,p,n,H,Rp),a in zip(rows_,bh(pv)):
    print(f"  {m} {p:24} n={n:4} Ddir={100*(Rp-H)/n:+5.1f} pFDR={a:.3f}{' *' if a<0.05 else ''}")
print("\n== Table 1 at 512 (none rows): strict cov, legacy strict acc, acc among scorable (unified)")
for m in MAIN:
    rows=by[("GSM8K",m,"none")]; N=len(rows)
    print(f"  {m[:7]} strict_cov={100*sum(r['o_strict'] for r in rows)/N:5.1f} legacy_strict_acc={100*sum(r['o_strict'] and r['oc'] for r in rows)/N:5.1f} unified_cov={100*sum(r['o_robust'] for r in rows)/N:5.1f} acc_among_unified={100*sum(r['oc'] for r in rows)/sum(r['o_robust'] for r in rows):5.1f}")
