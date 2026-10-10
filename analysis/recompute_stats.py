# WHY: recompute every paper number (Table 2, SVAMP, GSM-Symbolic, pooled shares, conditional rates)
#      from ONE export (data/scored_export.csv, made by analysis/export_scored.py) with ONE extractor
# PROCESS: per (dataset, model, pert): coverage, four-state, McNemar exact, BH per dataset,
#          conditional rates; pooled shares with a bootstrap over source problems; base acc at 512
# RESULT: printed tables in the paper's units. Run: python analysis/recompute_stats.py
import csv, collections, random, math
from math import comb
from pathlib import Path
random.seed(0)
ROOT = Path(__file__).resolve().parents[1]
R=list(csv.DictReader(open(ROOT/"data/scored_export.csv")))
# source-problem id: pair_id -> question text via the pairs files (cluster unit for the pooled bootstrap)
import json
def _loadq(path):
    d={}
    p=ROOT/path
    if p.exists():
        for l in open(p):
            if l.strip(): rr=json.loads(l); d[str(rr["id"])]=rr["q"].strip()
    return d
_Q={("GSM8K",False):_loadq("data/pairs/gsm8k_perturbed.jsonl"),("GSM8K",True):_loadq("data/additional_perturb/gsm8k_extra_perturbed.jsonl"),
    ("SVAMP",False):_loadq("data/pairs/svamp_perturbed_valid.jsonl"),("SVAMP",True):_loadq("data/additional_perturb/svamp_extra_perturbed.jsonl")}
_EXTRA={"irrelevant_context","question_prefix","sentence_reorder_light"}
_src={}
for r in R:
    qq=_Q.get((r["dataset"], r["pert"] in _EXTRA),{}).get(r["pair_id"])
    key=(r["dataset"], qq if qq is not None else "pid:"+r["pair_id"])
    r["src"]=_src.setdefault(key,len(_src))
for r in R:
    for k in ["o_strict","p_strict","o_robust","p_robust"]: r[k]=r[k]=="1"
    r["oc"]=r["o_robust"] and r["o_ans"]==r["o_gold"] and r["o_ans"]!=""
    r["pc"]=r["p_robust"] and r["p_ans"]==r["p_gold"] and r["p_ans"]!=""
    r["sc"]=r["o_robust"] and r["p_robust"]
def mcn(b,c):
    n=b+c; return 1.0 if n==0 else min(1.0, 2*sum(comb(n,k) for k in range(0,min(b,c)+1))/(2**n))
def bh(pv):
    m=len(pv); idx=sorted(range(m), key=lambda i: pv[i]); adj=[0.0]*m; prev=1.0
    for rank in range(m-1,-1,-1):
        i=idx[rank]; prev=min(prev, pv[i]*m/(rank+1)); adj[i]=prev
    return adj
def cell(rows):
    N=len(rows); s=[r for r in rows if r["sc"]]; n=len(s)
    SC=sum(r["oc"] and r["pc"] for r in s); SW=sum((not r["oc"]) and (not r["pc"]) for r in s)
    H=sum(r["oc"] and not r["pc"] for r in s); Rp=sum((not r["oc"]) and r["pc"] for r in s)
    W=sum((not r["oc"]) and (not r["pc"]) and r["o_ans"]!=r["p_ans"] for r in s)
    strict=sum(r["o_strict"] and r["p_strict"] and r["o_robust"] and r["p_robust"] for r in rows)  # marker-only = marker followed by a parseable number, both sides
    return dict(N=N,n=n,cov=100*n/N,strict=100*strict/N,SC=SC,SW=SW,H=H,R=Rp,W=W,
                condH=100*H/max(1,SC+H),condR=100*Rp/max(1,SW+Rp),p=mcn(H,Rp))
def show(title, cells):
    print(f"\n== {title}")
    print(f"{'cell':38} {'strict':>6} {'cov':>6} {'n':>5} {'SC':>5} {'SW':>5} {'H':>5} {'R':>5} {'W2W':>5} {'Ddir':>6} {'P(H|c)':>6} {'P(R|w)':>6} {'p':>7} {'pFDR':>6}")
    ks=list(cells); adj=bh([cells[k]["p"] for k in ks])
    for k,a in zip(ks,adj):
        c=cells[k]; n=c["n"]
        print(f"{k:38} {c['strict']:6.1f} {c['cov']:6.1f} {n:5} {100*c['SC']/n:5.1f} {100*c['SW']/n:5.1f} {100*c['H']/n:5.1f} {100*c['R']/n:5.1f} {100*c['W']/n:5.1f} {100*(c['R']-c['H'])/n:+6.1f} {c['condH']:6.1f} {c['condR']:6.1f} {c['p']:7.4f} {a:6.3f}{' *' if a<0.05 else ''}")
MAIN=["Meta-Llama-3-8B-Instruct","Qwen2.5-7B-Instruct","Mistral-7B-Instruct-v0.2"]
PTS=["name_swap","number_paraphrase","irrelevant_context","question_prefix","sentence_reorder_light"]
by=collections.defaultdict(list)
for r in R: by[(r["dataset"],r["model"],r["pert"])].append(r)
g={f"{m[:5]} / {p}":cell(by[("GSM8K",m,p)]) for m in MAIN for p in PTS}; show("GSM8K main (BH over 15)", g)
s={m[:7]:cell([r for p in PTS for r in by[("SVAMP",m,p)]]) for m in MAIN}; show("SVAMP (BH over 3)", s)
for m in MAIN:
    print("  SVAMP per-pert", m[:7], {p:len(by[("SVAMP",m,p)]) for p in PTS})
y={m[:7]:cell(by[("GSM-Symbolic",m,"symbolic_variant")]) for m in MAIN}; show("GSM-Symbolic (BH over 3)", y)
# size scan
SS=["Qwen2.5-1.5B-Instruct","Qwen2.5-7B-Instruct","Qwen2.5-14B-Instruct","Qwen2.5-32B-Instruct-GPTQ","Qwen2.5-Math-7B-Instruct"]
z={}
for m in SS:
    for p in PTS:
        rows=by[("GSM8K",m,p)]+by[("GSM8K-sizescan",m,p)]
        if rows: z[f"{m[8:]} / {p}"]=cell(rows)
show("Size scan (BH over all shown)", z)
# base accuracy at 512 on 'none' rows, original side
print("\n== Base accuracy (none rows, original side)")
for m in MAIN+["Qwen2.5-1.5B-Instruct","Qwen2.5-14B-Instruct","Qwen2.5-32B-Instruct-GPTQ","Qwen2.5-Math-7B-Instruct"]:
    rows=by[("GSM8K",m,"none")]+by[("GSM8K-sizescan",m,"none")]
    if not rows: continue
    N=len(rows); cov=sum(r["o_robust"] for r in rows); strict=sum(r["o_strict"] for r in rows)
    legacy=sum(r["oc"] for r in rows); among=sum(r["oc"] for r in rows if r["o_robust"])
    fin=collections.Counter(r["o_finish"] for r in rows)
    trunc=sum(1 for r in rows if r["o_finish"]=="length" and not r["o_strict"]); nocomp=sum(1 for r in rows if r["o_finish"]=="stop" and not r["o_strict"])
    print(f"  {m:28} N={N} strict={100*strict/N:5.1f} cov={100*cov/N:5.1f} legacy={100*legacy/N:5.1f} among_scorable={100*among/max(1,cov):5.1f} trunc_nomarker={100*trunc/N:4.1f} eos_nomarker={100*nocomp/N:4.1f}")
# pooled with cluster bootstrap
def pooled(rows, B=2000):
    s=[r for r in rows if r["sc"]]
    def lab(r):
        if r["oc"] and not r["pc"]: return "H"
        if (not r["oc"]) and r["pc"]: return "R"
        if (not r["oc"]) and (not r["pc"]) and r["o_ans"]!=r["p_ans"]: return "W"
        return None
    cl=collections.defaultdict(list)
    for r in s:
        cl[r["src"]].append(lab(r))  # keep every scorable observation of the source problem, changed or not
    keys=list(cl); tot=collections.Counter(x for k in keys for x in cl[k] if x); T=sum(tot.values())
    pt={k:100*tot[k]/T for k in "HRW"}
    bs={k:[] for k in "HRW"}
    for _ in range(B):
        c=collections.Counter(x for k in random.choices(keys,k=len(keys)) for x in cl[k] if x); t=sum(c.values())
        for k in "HRW": bs[k].append(100*c[k]/t)
    ci={k:(sorted(bs[k])[int(0.025*B)],sorted(bs[k])[int(0.975*B)-1]) for k in "HRW"}
    return T,pt,ci
print("\n== Pooled shares of answer changes (bootstrap over source problems; all scorable observations kept)")
G=[r for m in MAIN for p in PTS for r in by[("GSM8K",m,p)]]
S=[r for m in MAIN for p in PTS for r in by[("SVAMP",m,p)]]
for name,rows in [("GSM8K",G),("SVAMP",S),("GSM8K+SVAMP",G+S)]:
    T,pt,ci=pooled(rows); print(f"  {name:12} n_changes={T} H={pt['H']:.1f} [{ci['H'][0]:.1f},{ci['H'][1]:.1f}]  R={pt['R']:.1f} [{ci['R'][0]:.1f},{ci['R'][1]:.1f}]  W={pt['W']:.1f} [{ci['W'][0]:.1f},{ci['W'][1]:.1f}]")
# macro over 15 cells
mac=collections.Counter(); 
for k,c in g.items():
    t=c["H"]+c["R"]+c["W"]
    for x in "HRW": mac[x]+=100*c[x]/t/15
print(f"  GSM8K macro over 15 cells: H={mac['H']:.1f} R={mac['R']:.1f} W={mac['W']:.1f}")
# per-model conditional means
print("\n== Per-model mean conditional rates over 5 perts")
for m in MAIN:
    cs=[g[f'{m[:5]} / {p}'] for p in PTS]
    print(f"  {m[:7]} P(H|c)={sum(c['condH'] for c in cs)/5:.1f}  P(R|w)={sum(c['condR'] for c in cs)/5:.1f}  uncondH={sum(100*c['H']/c['n'] for c in cs)/5:.1f} uncondR={sum(100*c['R']/c['n'] for c in cs)/5:.1f}")
