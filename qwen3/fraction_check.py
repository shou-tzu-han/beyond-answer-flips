# WHY: The unified extractor reads a final answer written as a fraction ("#### 8/3") as its numerator. Appendix H
#      reports how many Qwen3 generations end in a fraction and whether reading the fraction correctly would
#      change any correctness label. This needs the generation text, so it runs on the FULL generation file
#      (available on request), not on the stripped file in data/qwen3/.
# PROCESS: for every side, take the text after </think>; find a final marker or \boxed with "a/b" or \frac{a}{b};
#          compare the fraction's value with the gold answer; list pairs whose correctness would change.
# RESULT: "generations with a fraction answer: 2   correctness would change: 0" for the run in the paper.
# Usage: python qwen3/fraction_check.py qwen3_full.jsonl
import json, re, sys
FR = re.compile(r"(?:####|\\boxed\{)\s*\$?\s*(?:\\[dt]?frac\{(-?\d+)\}\{(\d+)\}|(-?\d+)\s*/\s*(\d+))")
n_frac, changed = 0, []
for l in open(sys.argv[1]):
    r = json.loads(l)
    for s in ("original", "perturbed"):
        t = r[f"{s}_generation"]
        if "</think>" not in t: continue
        m = FR.findall(t.split("</think>", 1)[1])
        if not m: continue
        n_frac += 1
        a, b, c, d = m[-1]
        num, den = (int(a), int(b)) if a else (int(c), int(d))
        new_ok = abs(num / den - float(r["gold_answer"])) < 1e-9
        if (r[f"{s}_answer_B"] == r["gold_answer"]) != new_ok:
            changed.append((r["perturbation_type"], r["pair_id"], s, r["gold_answer"], r[f"{s}_answer_B"], f"{num}/{den}"))
print(f"generations with a fraction answer: {n_frac}   correctness would change: {len(changed)}")
for c in changed: print("  ", c)
