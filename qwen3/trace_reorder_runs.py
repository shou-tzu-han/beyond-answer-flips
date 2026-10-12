# WHY: The 16,384-token reordering cell is an independent run, so its larger effect could come either from
#      pairs that were unscorable at 4,096 tokens or from different generation paths changing scorable
#      outcomes. Tracing each pair's state across the two runs separates the two.
# PROCESS: for every reordering pair, take its four-state label (SC / SW / Hurt / Repair / unscorable) under
#          reading B in the 4,096-token run and in the 16,384-token run; cross-tabulate, for preserved (Y)
#          pairs and for all pairs.
# RESULT: lines like "16k Hurt: from 4k -> {'Hurt': 7, 'SC': 1, 'SW': 1, 'unscorable': 22}".
# Run from the repository root: python qwen3/trace_reorder_runs.py
import json, csv, collections
lab = {r["id"]: r["label"] for r in csv.DictReader(open("data/reorder_validity_full.csv"))}
r4 = {r["key"]: r for r in map(json.loads, open("data/qwen3/qwen3_full_scored.jsonl")) if r["perturbation_type"] == "sentence_reorder_light"}
r16 = {r["key"]: r for r in map(json.loads, open("data/qwen3/qwen3_reorder16k_scored.jsonl"))}
def state(r):
    o, p, g = r["original_answer_B"], r["perturbed_answer_B"], r["gold_answer"]
    if o is None or p is None: return "unscorable"
    return {(1, 1): "SC", (0, 0): "SW", (1, 0): "Hurt", (0, 1): "Repair"}[(o == g, p == g)]
for L in ("Y", "all"):
    t = collections.Counter((state(r4[k]), state(r)) for k, r in r16.items() if L == "all" or lab[r["pair_id"]] == L)
    print(f"== {L} pairs")
    for s16 in ("Hurt", "Repair"):
        print(f"  16k {s16}: from 4k ->", {a: c for (a, b), c in sorted(t.items()) if b == s16})
