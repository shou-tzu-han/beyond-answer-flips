import sys, csv, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from unified_extraction import HASH, FB, norm, load, MODELS, ROOT
random.seed(0)
files = {
  "GSM8K": lambda m: [ROOT/f"data/clean_regen/regen_{m}.jsonl", ROOT/f"data/additional_perturb/regen_{m}_extra.jsonl"],
  "SVAMP": lambda m: [ROOT/f"data/svamp_regen/regen_{m}_svamp_valid.jsonl", ROOT/f"data/svamp_regen/regen_{m}_svamp_extra.jsonl"],
  "GSM-Symbolic": lambda m: [ROOT/f"data/clean_regen/regen_{m}_gsm_symbolic_dualgold.jsonl"],
}
cands = {d: [] for d in files}
for d, fn in files.items():
    for m, short in MODELS.items():
        rows = []
        for p in fn(m):
            if p.exists(): rows += load(p)
        k = 0
        for r in rows:
            for side in ("original", "perturbed"):
                t = r.get(f"{side}_generation") or ""
                if "####" not in t or HASH.findall(t): continue
                tail = t.rsplit("####", 1)[-1]
                mm = FB.search(tail) or FB.search(t)
                if not mm: continue
                gold = r.get("gold_answer") if d != "GSM-Symbolic" else (r.get("gold_orig") if side == "original" else r.get("gold_pert"))
                cands[d].append(dict(dataset=d, model=short, pair_id=r.get("pair_id"), side=side,
                    extracted=norm(mm.group(1)), gold=norm(gold), via="tail" if FB.search(tail) else "whole",
                    text_tail=t[-700:].replace("\n", " | "), faithful_extraction=""))
                k += 1
        print(f"{d:13} {short:8} marker-then-text outputs read by step 2: {k}")
out = ROOT/"data/fallback_audit_marker_text.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["dataset","model","pair_id","side","extracted","gold","via","text_tail","faithful_extraction"])
    w.writeheader()
    for d, lst in cands.items():
        for row in random.sample(lst, min(40, len(lst))): w.writerow(row)
print(f"written: {out}")
