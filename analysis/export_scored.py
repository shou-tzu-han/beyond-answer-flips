import sys, csv, glob, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from unified_extraction import unified, norm, load, ROOT
def short(fn):
    m = re.search(r"regen_(.+?)(?:_svamp_valid|_svamp_extra|_extra|_gsm_symbolic_dualgold)?\.jsonl$", fn)
    return m.group(1) if m else fn
specs = []
for p in sorted(glob.glob(str(ROOT/"data/clean_regen/regen_*.jsonl"))):
    if p.endswith("_gsm_symbolic.jsonl"): continue
    specs.append(("GSM-Symbolic" if "dualgold" in p else "GSM8K", p))
for p in sorted(glob.glob(str(ROOT/"data/additional_perturb/regen_*_extra.jsonl"))): specs.append(("GSM8K", p))
for p in sorted(glob.glob(str(ROOT/"data/svamp_regen/regen_*.jsonl"))): specs.append(("SVAMP", p))
mss = sorted(glob.glob(str(ROOT/"data/model_size_scan/regen_*.jsonl")))
if not mss: print("WARNING: data/model_size_scan has no regen_*.jsonl")
for p in mss: specs.append(("GSM8K-sizescan", p))
out = ROOT/"data/scored_export.csv"
cols = ["dataset","model","pert","pair_id","o_strict","p_strict","o_robust","p_robust","o_ans","p_ans","o_gold","p_gold","o_finish","p_finish"]
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    for d, p in specs:
        rows = load(p); m = short(Path(p).name); k = 0
        for r in rows:
            oa, os_, or_ = unified(r.get("original_generation"), r.get("original_answer"), None)
            pa, ps_, pr_ = unified(r.get("perturbed_generation"), r.get("perturbed_answer"), None)
            if d == "GSM-Symbolic": og, pg = norm(r.get("gold_orig")), norm(r.get("gold_pert"))
            else: og = pg = norm(r.get("gold_answer"))
            w.writerow([d, m, r.get("perturbation_type"), r.get("pair_id"), int(os_), int(ps_), int(or_), int(pr_),
                        oa, pa, og, pg, r.get("original_finish_reason"), r.get("perturbed_finish_reason")]); k += 1
        print(f"{d:14} {m:32} rows={k}")
print(f"written: {out}")
