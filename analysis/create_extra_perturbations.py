# WHY: the old version hardcoded three GSM8K perturbations that did not match the
#      SVAMP ones (vacuous appended sentence, one fixed prefix, question moved to front).
#      Now both datasets use the same functions from pipeline/perturbations.py.
# PROCESS: read data/pairs/gsm8k_perturbed.jsonl, keep one row per problem
#      (the "none" rows; the rebuilt gsm8k_perturbed.jsonl has one per problem), apply the three EXTRA_PERTS with a
#      seeded rng, skip a row when the perturbation fails (too few sentences),
#      write the same schema as before.
# RESULT: data/additional_perturb/gsm8k_extra_perturbed.jsonl, same fields and
#      same dedup rule. Prints the count written and the fail count per type.
#      All downstream analysis scripts read it unchanged, but their numbers must be rerun.
#
# Dry run, verified against the pasted old file: id counter, schema, dedup key,
# input/output paths unchanged. Assumed: nothing in analysis/ imports this script.

import json, random, sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.perturbations import EXTRA_PERTS

inp = ROOT / "data/pairs/gsm8k_perturbed.jsonl"
out = ROOT / "data/additional_perturb/gsm8k_extra_perturbed.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)

SEED = 43  # same seed value as the SVAMP extra build
rng = random.Random(SEED)

seen = set()
rows = []
fail = Counter()

def add(row, new_id, pert_type, q_pert):
    key = (row["id"], pert_type)
    if key in seen:
        return
    seen.add(key)
    rows.append({
        "id": new_id,
        "q": row["q"],
        "q_pert": q_pert,
        "label": row["label"],
        "pert_fail": False,
        "pert_type": pert_type
    })

base = []
with open(inp) as f:
    for line in f:
        r = json.loads(line)
        if r.get("pert_type") == "none":
            base.append(r)

new_id = 0
for r in base:
    q = r["q"].strip()
    for pt, fn in EXTRA_PERTS.items():
        q_pert, failed = fn(q, rng)
        if failed:
            fail[pt] += 1
            continue
        add(r, new_id, pt, q_pert)
        new_id += 1

with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Wrote {len(rows)} extra perturbation pairs -> {out}")
for pt in EXTRA_PERTS:
    print(f"  {pt}: skipped (pert_fail) {fail[pt]}/{len(base)}")
