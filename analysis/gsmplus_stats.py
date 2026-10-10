# WHY: Reproduce Table 4 (GSM-Plus, 512 tokens) and Table 11 (200 tokens) of the paper from the released
#      generation files, under the unified extractor (paper Sec. 3.4), the naive last-number extractor, and
#      truncation / EOS-no-marker accounting.
# PROCESS: for each model x budget x variant type: (1) truncation = finish_reason==length and no marker;
#          EOS-no-marker = finish_reason==stop and no marker; (2) naive: marker else last number, raw
#          disagreement, H, R, W2W share; (3) unified: scorable pairs, SC/SW/H/R/W, Ddir, exact McNemar;
#          (4) Benjamini-Hochberg over the six cells per budget.
# RESULT: one table per budget on stdout, plus BH-adjusted p-values. Run: python analysis/gsmplus_stats.py
#         Expects data/gsmplus/regen_<model>_gsmplus_b<budget>.jsonl (six files).
import json, re, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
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
def naive(t):
    t = t or ""; m = HASH.findall(t)
    if m: return norm(m[-1])
    n = NUM.findall(t); return norm(n[-1]) if n else None
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
def bh(pv):
    m = len(pv); idx = sorted(range(m), key=lambda i: pv[i]); adj = [0] * m; prev = 1.0
    for r in range(m - 1, -1, -1):
        i = idx[r]; prev = min(prev, pv[i] * m / (r + 1)); adj[i] = prev
    return adj
MODELS = [("Qwen2.5-7B-Instruct", "Qwen"), ("Meta-Llama-3-8B-Instruct", "Llama"), ("Mistral-7B-Instruct-v0.2", "Mistral")]
for b in (200, 512):
    print(f"\n== GSM-Plus, budget {b} ==")
    print(f"{'cell':18}{'trunc%':>7}{'eosNoM%':>8}{'cov%':>6} | naive {'acc_o':>6}{'flip%':>6}{'H%':>5}{'R%':>5}{'w2w/flip%':>10} | unified {'n':>5}{'acc_o':>6}{'H%':>5}{'R%':>5}{'W%':>5}{'Ddir':>6}{'p':>8}")
    cells = []
    for tag, s in MODELS:
        rows = [json.loads(l) for l in open(ROOT / f"data/gsmplus/regen_{tag}_gsmplus_b{b}.jsonl")]
        for pt in ("problem_understanding", "distraction_insertion"):
            sub = [r for r in rows if r["perturbation_type"] == pt]; n = len(sub)
            gens = [(r["original_generation"], r["original_finish_reason"]) for r in sub] + [(r["perturbed_generation"], r["perturbed_finish_reason"]) for r in sub]
            trunc = sum(fr == "length" and "####" not in g for g, fr in gens) / len(gens)
            eos = sum(fr == "stop" and "####" not in g for g, fr in gens) / len(gens)
            nd = nh = nr = nw = na = 0
            for r in sub:
                g = norm(r["gold_answer"]); oa = naive(r["original_generation"]); pa = naive(r["perturbed_generation"])
                oc, pc, d = oa == g, pa == g, oa != pa
                nd += d; nh += oc and not pc; nr += (not oc) and pc; nw += d and not oc and not pc; na += oc
            sc = []
            for r in sub:
                oa, ok1 = unified(r["original_generation"]); pa, ok2 = unified(r["perturbed_generation"])
                if ok1 and ok2: sc.append((oa, pa, norm(r["gold_answer"])))
            m = len(sc); H = sum(o == g and p != g for o, p, g in sc); R = sum(o != g and p == g for o, p, g in sc)
            W = sum(o != g and p != g and o != p for o, p, g in sc); acc = sum(o == g for o, p, g in sc)
            p = mcn(H, R); cells.append((f"{s}/{pt[:8]}", H, R, m, p))
            print(f"{s+'/'+pt[:8]:18}{100*trunc:7.1f}{100*eos:8.1f}{100*m/n:6.1f} | {100*na/n:12.1f}{100*nd/n:6.1f}{100*nh/n:5.1f}{100*nr/n:5.1f}{100*nw/max(nd,1):10.1f} | {m:13}{100*acc/m:6.1f}{100*H/m:5.1f}{100*R/m:5.1f}{100*W/m:5.1f}{100*(R-H)/m:+6.1f}{p:8.4f}")
    for (k, H, R, m, p), a in zip(cells, bh([c[4] for c in cells])):
        print(f"  BH: {k:18} Ddir={100*(R-H)/m:+.1f} p={p:.4f} pFDR={a:.4f}{' *' if a < 0.05 else ''}")
