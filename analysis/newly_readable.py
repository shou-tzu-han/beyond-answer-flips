# WHY: A reviewer asks whether the problems that become readable when the budget rises from 200 to 512
#      tokens had already stated their answer at 200 tokens (an extraction problem) or had not finished
#      their reasoning (a budget problem). Table 1 shows legacy accuracy rising by up to 70 points while
#      accuracy on shared items moves by at most 5; that contrast alone does not tell the two cases apart.
# PROCESS: 1) for each model, read the 200- and 512-token sweep files (data/budget_regen), original side
#             only (the same 1,319 GSM8K questions at both budgets; the perturbed side differs by pair type);
#          2) "readable" = a number follows the last #### marker (the sweep's coverage rule in Table 1);
#          3) newly readable = not readable at 200 and readable at 512;
#          4) classify each newly readable problem by its 200-token output:
#             EOS = finished normally without a readable marker (finish_reason=stop): the model ended its
#                   answer, so the problem is format, not budget;
#             NOT_FINISHED = hit the cap (finish_reason=length) and the 512-token final answer never
#                   appears as a number in the 200-token text: the final value was not yet computed;
#             UNDETERMINED = hit the cap and the 512-token final answer does appear as a number in the
#                   200-token text: it may be the stated answer or an intermediate value;
#             for every class, record whether the 512-token answer is correct, and whether the 200-token
#             text is a prefix of the 512-token text (same trajectory, separate runs);
#          5) print counts per model, also restricted to problems whose 512-token answer is correct (these
#             drive the accuracy rise), and write a seeded sample of 4 outputs per class and model for reading.
# RESULT: one table per model, e.g.
#           Llama  newly readable 214 | EOS 20 (correct@512 15) | NOT_FINISHED 150 (...) | UNDETERMINED 44 (...)
#         plus analysis/newly_readable_sample.txt. How to read: NOT_FINISHED is a lower bound on the share
#         that needed more budget to reason; EOS is format non-compliance; UNDETERMINED needs reading.
# DRY-RUN NOTES (verified vs assumed):
#   verified: sweep files have 1,319 rows per model and budget with original_generation,
#             original_finish_reason, gold_answer (checked); the HASH regex and norm() are copied from
#             analysis/unified_extraction.py; Table 1 coverage counts the marker only.
#   assumed:  a number match in text is a weak signal (it can be an intermediate value), which is why it
#             only moves a problem into UNDETERMINED and never into "already stated".
#   artifact risk: if 200-token and 512-token runs diverge early, the 200-token text may follow another
#             trajectory; the prefix rate is printed so this can be judged.
import json, re, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODELS = {"Meta-Llama-3-8B-Instruct": "Llama", "Qwen2.5-7B-Instruct": "Qwen", "Mistral-7B-Instruct-v0.2": "Mistral"}
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except ValueError: return t or None
def marker(text):
    m = HASH.findall(text or ""); return norm(m[-1]) if m else None
def load(m, b):
    return {r["pair_id"]: r for r in (json.loads(l) for l in open(ROOT / f"data/budget_regen/regen_{m}_b{b}.jsonl") if l.strip())}
rnd = random.Random(20261011); sample = []
for m, short in MODELS.items():
    a, b = load(m, 200), load(m, 512)
    cls = {"EOS": [], "NOT_FINISHED": [], "UNDETERMINED": []}; prefix = 0
    for pid, r2 in a.items():
        r5 = b[pid]; t2, t5 = r2["original_generation"], r5["original_generation"]
        if marker(t2) is not None or marker(t5) is None: continue
        ans5 = marker(t5); gold = norm(r5["gold_answer"])
        prefix += t5.startswith(t2)
        if r2["original_finish_reason"] != "length": c = "EOS"
        elif ans5 in {norm(x) for x in NUM.findall(t2)}: c = "UNDETERMINED"
        else: c = "NOT_FINISHED"
        cls[c].append((pid, ans5 == gold, t2, ans5, gold))
    n = sum(len(v) for v in cls.values())
    parts = " | ".join(f"{k} {len(v)} ({100*len(v)/max(1,n):.0f}%, correct@512 {sum(x[1] for x in v)})" for k, v in cls.items())
    print(f"{short:8} newly readable {n} | {parts} | 200-text is prefix of 512-text: {prefix}/{n}")
    nc = sum(sum(x[1] for x in v) for v in cls.values())
    print(f"{'':8} of these, correct at 512: {nc} | " + " | ".join(f"{k} {sum(x[1] for x in v)} ({100*sum(x[1] for x in v)/max(1,nc):.0f}%)" for k, v in cls.items()))
    for k in ("UNDETERMINED", "EOS", "NOT_FINISHED"):
        for x in rnd.sample(cls[k], min(4, len(cls[k]))): sample.append((short, k) + x)
with open(ROOT / "analysis/newly_readable_sample.txt", "w") as fo:
    for short, k, pid, ok, t2, ans5, gold in sample:
        fo.write(f"=== {short} {k} pair {pid} | 512 answer {ans5} | gold {gold} | correct@512 {ok}\n...{t2[-500:]}\n\n")
print(f"sample written: {len(sample)} outputs")
