# WHY: A reviewer asks for a check of ALL pairs of the four mechanical perturbations, not a sample of 100.
# PROCESS: (1) Rule check of all 4,668 applied pairs (no model output is used):
#              irrelevant_context / question_prefix = one fixed sentence + space + the unchanged original;
#              number_paraphrase = same tokens, 1 or 2 digits (0-20) replaced by the matching number word;
#              name_swap = same tokens, exactly one word replaced everywhere by one new name not already in the problem.
#          (2) Read mechanical_screen_labels.csv: the 208 cases that a screen marked as doubtful, each read by hand and
#              labeled Y (preserved), N (not preserved) or U (uncertain), with a reason.
#          (3) name_swap and number_paraphrase effects for every model: all pairs; without the pairs labeled N or U;
#              and (name_swap only) without all pairs whose replaced word is not a person's name.
#              Models: the ones in data/scored_export.csv, plus any api_*.jsonl files given as extra arguments.
# RESULT: printed counts and one line per model and subset. Nothing is written to disk.
# USAGE:  python mech_full_check.py <repo folder> <mechanical_screen_labels.csv> [api_*.jsonl ...]
# WHAT WOULD MAKE A NUMBER HERE AN ARTIFACT: the screen is a set of rules, so a doubtful pair that no rule marks was not
#          read; the labels are one annotator's judgment. (1) depends on neither.
import csv, json, re, sys, collections
repo, labfile, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, repo + "/pipeline"); sys.path.insert(0, ".")
from perturbations import IRRELEVANT, PREFIXES, NAMES, DIGITS_TO_WORDS
from run_api_model import mcn, unified, norm
W2D = {w: d for d, w in DIGITS_TO_WORDS.items()}
tok = lambda s: re.findall(r"\w+|[^\w\s]", s)
rows = []
for f in ["data/pairs/gsm8k_perturbed.jsonl", "data/additional_perturb/gsm8k_extra_perturbed.jsonl"]:
    rows += [json.loads(l) for l in open(repo + "/" + f)]
res = collections.defaultdict(collections.Counter)
for r in rows:
    p, q, qp = r["pert_type"], r["q"], r["q_pert"]
    if p in ("none", "sentence_reorder_light") or r["pert_fail"]: continue
    res[p]["N"] += 1
    if p == "irrelevant_context": ok = any(qp == s + " " + q for s in IRRELEVANT)
    elif p == "question_prefix":  ok = any(qp == s + " " + q for s in PREFIXES)
    else:
        a, b = tok(q), tok(qp); ok = len(a) == len(b)
        diff = [(x, y) for x, y in zip(a, b) if x != y] if ok else []
        if p == "number_paraphrase": ok = ok and 1 <= len(diff) <= 2 and all(W2D.get(y) == x for x, y in diff)
        else:
            ok = ok and len(set(diff)) == 1
            if ok: x, y = diff[0]; ok = y in NAMES and y not in a and x not in b
    res[p]["pass"] += ok
print("(1) RULE CHECK, all applied pairs")
for p in ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix"]:
    print(f"  {p:20} N={res[p]['N']:5}  conform to the edit rule: {res[p]['pass']:5}  other: {res[p]['N'] - res[p]['pass']}")
print(f"  total N={sum(v['N'] for v in res.values())}")
L = list(csv.DictReader(open(labfile)))
print(f"\n(2) SCREENED CASES READ BY HAND: {len(L)}")
for k, v in sorted(collections.Counter((r["perturbation"], r["label"]) for r in L).items()): print(f"  {k[0]:20} {k[1]}: {v}")
bad = {p: {r["pair_id"] for r in L if r["perturbation"] == p and r["label"] != "Y"} for p in ["name_swap", "number_paraphrase"]}
nonname = {r["pair_id"] for r in L if r["screen"].startswith("replaced word is not")}
print(f"  pairs labeled N or U: name_swap {len(bad['name_swap'])}, number_paraphrase {len(bad['number_paraphrase'])}; name_swap pairs whose replaced word is not a name: {len(nonname)}")
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(repo + "/data/scored_export.csv")):
    if r["dataset"] == "GSM8K" and r["pert"] in bad and "Math" not in r["model"]:
        orb, prb = r["o_robust"] == "1", r["p_robust"] == "1"
        by[r["model"]][r["pert"]].append({"id": r["pair_id"], "orb": orb, "prb": prb,
                                         "oc": orb and r["o_ans"] == r["o_gold"], "pc": prb and r["p_ans"] == r["o_gold"]})
for f in extra:
    R = [json.loads(l) for l in open(f) if l.strip()]; orig = {r["qh"]: unified(r["text"]) for r in R if r["kind"] == "orig"}
    for r in R:
        if r["kind"] == "pert" and r["pert"] in bad and r["qh"] in orig:
            (oa, _, orb), (pa, _, prb) = orig[r["qh"]], unified(r["text"]); g = norm(r["gold"])
            by[R[0]["model"]][r["pert"]].append({"id": r["key"].split("|")[2], "orb": orb, "prb": prb,
                                                 "oc": orb and oa is not None and oa == g, "pc": prb and pa is not None and pa == g})
def st(rs):
    sc = [r for r in rs if r["orb"] and r["prb"]]; n = len(sc)
    if not n: return "no scorable pairs"
    H = sum(r["oc"] and not r["pc"] for r in sc); R = sum(not r["oc"] and r["pc"] for r in sc)
    return f"N={len(rs):4} Ddir={100*(R-H)/n:+5.1f} p={mcn(H, R):.4f} (H={H}, R={R})"
print("\n(3) EFFECTS (Ddir = Repair minus Hurt, in points; exact McNemar p, uncorrected)")
for m in by:
    print(f"  {m}")
    for p in ["name_swap", "number_paraphrase"]:
        rs = by[m][p]
        print(f"    {p:18} all pairs:              {st(rs)}")
        print(f"    {'':18} without N and U pairs:  {st([r for r in rs if r['id'] not in bad[p]])}")
        if p == "name_swap": print(f"    {'':18} without all non-names:  {st([r for r in rs if r['id'] not in nonname])}")
