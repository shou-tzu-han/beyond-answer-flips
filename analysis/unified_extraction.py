"""Unified extraction protocol applied to EVERY dataset, per reviewer:
  1. number after '####' if present   2. else explicit final-answer form ("the answer is N")
  3. else UNSCORABLE (never an arbitrary last number)
Reports strict-marker coverage AND robust coverage; BH-corrected McNemar per dataset.
Also: restructured Table 1 and a 100-pair validity-audit sample per perturbation.
Run: python analysis/unified_extraction.py
"""
import json, re, random, csv
from pathlib import Path
from collections import defaultdict, Counter
from math import comb
random.seed(0)
ROOT = Path(__file__).resolve().parents[1]
MODELS = {"Meta-Llama-3-8B-Instruct":"Llama","Qwen2.5-7B-Instruct":"Qwen","Mistral-7B-Instruct-v0.2":"Mistral"}
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB   = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
def norm(a):
    if a is None: return None
    t=str(a).replace(",","").replace("$","").strip().strip(".")
    try:
        v=float(t); return str(int(v)) if v.is_integer() else str(v)
    except (ValueError,TypeError): return t.strip() or None
def _failed_ids(regen_path):
    """pair_ids whose pairs-file row has pert_fail=True (identical prompt, nothing to measure)."""
    s=str(regen_path)
    if "svamp_extra" in s:      pf=ROOT/"data/additional_perturb/svamp_extra_perturbed.jsonl"
    elif "svamp" in s:          return set()   # svamp_valid is already filtered
    elif "gsm_symbolic" in s:   return set()
    elif "_extra" in s:         pf=ROOT/"data/additional_perturb/gsm8k_extra_perturbed.jsonl"
    else:                       pf=ROOT/"data/pairs/gsm8k_perturbed.jsonl"
    if not pf.exists(): return set()
    return {str(r["id"]) for r in (json.loads(l) for l in open(pf) if l.strip()) if r.get("pert_fail")}
def load(p):
    p=Path(p)
    if not p.exists(): return []
    bad=_failed_ids(p)
    return [r for r in (json.loads(l) for l in open(p) if l.strip()) if str(r.get("pair_id")) not in bad]
def mcn(b,c):
    n=b+c; return 1.0 if n==0 else min(1.0, 2*sum(comb(n,k) for k in range(0,min(b,c)+1))/(2**n))
def bh(pv):
    m=len(pv); idx=sorted(range(m), key=lambda i: pv[i]); adj=[0.0]*m; prev=1.0
    for rank in range(m-1,-1,-1):
        i=idx[rank]; prev=min(prev, pv[i]*m/(rank+1)); adj[i]=prev
    return adj

def unified(text, stored_answer, strict_marker):
    """Returns (answer, strict_ok, robust_ok). Main-file text is truncated AT '####',
    so when the marker is present we use the stored answer (= strict extraction)."""
    t=text or ""
    if "####" in t:
        m=HASH.findall(t)
        a = norm(m[-1]) if m else norm(stored_answer)
        if a is None:  # marker present but no number after it: apply the explicit-answer rule
            tail = t.rsplit("####", 1)[-1]
            fm = FB.search(tail) or FB.search(t)
            if fm: return norm(fm.group(1)), True, True
        return a, True, a is not None
    m=FB.search(t)
    if m: return norm(m.group(1)), False, True
    return None, False, False

def score_rows(rows, gold_key="gold_answer"):
    out=[]
    for r in rows:
        oa,os_,or_=unified(r.get("original_generation"), r.get("original_answer"), None)
        pa,ps_,pr_=unified(r.get("perturbed_generation"), r.get("perturbed_answer"), None)
        g=norm(r.get(gold_key))
        d=dict(r); d.update(_oa=oa,_pa=pa,_strict=os_ and ps_,_robust=or_ and pr_,
                            _oc=(oa is not None and oa==g),_pc=(pa is not None and pa==g))
        out.append(d)
    return out

def table(name, cells_rows, correct_by_gold=True):
    """cells_rows: dict label -> list of scored rows. Prints coverage, four-state, BH."""
    print(f"\n{'='*84}\n{name}\n{'='*84}")
    print(f"{'cell':34} {'strict%':>7} {'robust%':>7} {'n':>5} {'SC':>5} {'SW':>5} {'Hurt':>5} {'Rep':>5} {'Ddir':>6} {'p':>7} {'pFDR':>6}")
    keys=list(cells_rows); stats=[]; pv=[]
    for k in keys:
        rows=cells_rows[k]; N=len(rows)
        sc_=[r for r in rows if r["_robust"]]; n=len(sc_)
        if n==0: continue
        SC=sum(r["_oc"] and r["_pc"] for r in sc_); SW=sum((not r["_oc"]) and (not r["_pc"]) for r in sc_)
        H=sum(r["_oc"] and not r["_pc"] for r in sc_); Rp=sum((not r["_oc"]) and r["_pc"] for r in sc_)
        stats.append((k,100*sum(r["_strict"] for r in rows)/N,100*n/N,n,SC,SW,H,Rp)); pv.append(mcn(H,Rp))
    adj=bh(pv) if pv else []
    for (k,st,rb,n,SC,SW,H,Rp),p,pa in zip(stats,pv,adj):
        print(f"{k:34} {st:7.1f} {rb:7.1f} {n:5} {100*SC/n:5.1f} {100*SW/n:5.1f} {100*H/n:5.1f} {100*Rp/n:5.1f} {100*(Rp-H)/n:+6.1f} {p:7.4f} {pa:6.3f}{' *' if pa<0.05 else ''}")
    return {k:dict(n=n,SC=SC,SW=SW,H=H,R=Rp,rows=[r for r in cells_rows[k] if r["_robust"]]) for (k,st,rb,n,SC,SW,H,Rp) in stats}

# ---------------- GSM8K ----------------
PTS=["name_swap","number_paraphrase","irrelevant_context","question_prefix","sentence_reorder_light"]
gsm={}
for m,short in MODELS.items():
    rows=score_rows(load(ROOT/f"data/clean_regen/regen_{m}.jsonl")+load(ROOT/f"data/additional_perturb/regen_{m}_extra.jsonl"))
    for pt in PTS: gsm[f"{short} / {pt}"]=[r for r in rows if r.get("perturbation_type")==pt]
G=table("GSM8K (unified extractor)", gsm)

# ---------------- SVAMP ----------------
sv={}
for m,short in MODELS.items():
    rows=score_rows(load(ROOT/f"data/svamp_regen/regen_{m}_svamp_valid.jsonl"))
    sv[short]=[r for r in rows if r.get("perturbation_type")!="none"]
S=table("SVAMP (unified extractor; BH over 3 models)", sv)

# ---------------- GSM-Symbolic (dual gold: perturbed side scored vs its own gold) ----------------
gs={}
for m,short in MODELS.items():
    rows=load(ROOT/f"data/clean_regen/regen_{m}_gsm_symbolic_dualgold.jsonl")
    # detect gold field names
    if rows:
        k0=rows[0]; gk_o=next((k for k in k0 if "gold" in k and "orig" in k), "gold_answer")
        gk_p=next((k for k in k0 if "gold" in k and ("pert" in k or "var" in k)), gk_o)
        out=[]
        for r in rows:
            oa,os_,or_=unified(r.get("original_generation"), r.get("original_answer"), None)
            pa,ps_,pr_=unified(r.get("perturbed_generation"), r.get("perturbed_answer"), None)
            d=dict(r); d.update(_oa=oa,_pa=pa,_strict=os_ and ps_,_robust=or_ and pr_,
                _oc=(oa is not None and oa==norm(r.get(gk_o))), _pc=(pa is not None and pa==norm(r.get(gk_p))))
            out.append(d)
        gs[short]=[r for r in out if r.get("perturbation_type")!="none"]
        print(f"  [GSM-Symbolic gold keys used: original='{gk_o}' perturbed='{gk_p}']")
Y=table("GSM-Symbolic (unified extractor; BH over 3 models)", gs)

# ---------------- Pooled GSM8K + SVAMP ----------------
def lab(r):
    ch=str(r["_oa"])!=str(r["_pa"])
    if r["_oc"] and not r["_pc"]: return "H"
    if (not r["_oc"]) and r["_pc"]: return "R"
    if (not r["_oc"]) and (not r["_pc"]) and ch: return "W"
    return None
print(f"\n{'='*84}\nPOOLED DECOMPOSITION (robust-scorable pairs)\n{'='*84}")
for name,src in [("GSM8K",G),("SVAMP",S),("GSM8K+SVAMP",{**G,**{'sv_'+k:v for k,v in S.items()}})]:
    l=[x for c in src.values() for x in (lab(r) for r in c["rows"]) if x]; k=Counter(l); t=len(l)
    print(f"  {name:12} Hurt={100*k['H']/t:.1f}%  Repair={100*k['R']/t:.1f}%  W2W={100*k['W']/t:.1f}%  (n_changes={t})")

# ---------------- Table 1 restructured ----------------
print(f"\n{'='*84}\nTABLE 1 RESTRUCTURED: budget | coverage | legacy apparent acc | acc among scorable\n{'='*84}")
for m,short in MODELS.items():
    # 512 budget: unperturbed side of 'none' rows in main file
    rows=load(ROOT/f"data/clean_regen/regen_{m}.jsonl"); none=[r for r in rows if r.get("perturbation_type")=="none"]
    sc=[]; 
    for r in none:
        a,st,rb=unified(r.get("original_generation"), r.get("original_answer"), None); sc.append((rb, a is not None and a==norm(r.get("gold_answer")), r.get("original_correct")))
    cov=100*sum(x[0] for x in sc)/len(sc); legacy=100*sum(bool(x[2]) for x in sc)/len(sc)
    amongsc=100*sum(x[1] for x in sc if x[0])/max(1,sum(x[0] for x in sc))
    print(f"  {short:8} 512  coverage={cov:5.1f}%  legacy_acc={legacy:5.1f}%  acc_among_scorable={amongsc:5.1f}%   (n={len(sc)})")
    # 200 budget: baseline_broken (text is a 200-char snippet; use stored flags only)
    fn={"Meta-Llama-3-8B-Instruct":"metrics_llama3","Qwen2.5-7B-Instruct":"metrics_qwen7b","Mistral-7B-Instruct-v0.2":"metrics_mistral7b"}[m]
    b=load(ROOT/f"data/baseline_broken/{fn}.jsonl")
    if b:
        ef=sum(1 for r in b if r.get("extract_fail")); legacy=100*sum(bool(r.get("correct")) for r in b)/len(b)
        print(f"  {short:8} 200  marker-coverage~{100*(1-ef/len(b)):5.1f}%  legacy_acc={legacy:5.1f}%   (text stored as 200-char snippet; scorable acc not recoverable)")

# Validity-audit sample: now produced by analysis/make_validity_sample.py and labeled by apply_validity_labels.py; do not regenerate here.
