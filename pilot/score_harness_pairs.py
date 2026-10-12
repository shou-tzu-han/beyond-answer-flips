# WHY: The paper's paired analysis, run inside LM Evaluation Harness v0.4.13 (Qwen2.5-7B-Instruct, native 5-shot
#      gsm8k setup) at the default 256-token limit and at 1,024 tokens. Questions: (1) in this framework, does the
#      answer-change (flip) rate also overstate the net accuracy change, i.e. how much of it is Hurt, Repair and
#      wrong-to-wrong? (2) does the budget change these paired numbers when scored the Harness way?
# PROCESS: 0) checks (stop with "STOP:" if any fails): one samples file per task and budget; 1,319 distinct doc_id
#             per task, both filters present; the "none" task has the SAME prompt as the native run for all 1,319
#             questions (prompt_hash), which proves the few-shot examples line up by position; for every other
#             task, the few-shot part of the prompt (all text before the last "Question:") equals the native one
#             for every real pair; no prompt is cut (prompt tokens + budget <= max_model_len);
#          1) original side = native gsm8k run (out<budget>), perturbed side = gsm8k_pert_<type> run (pert<budget>),
#             matched by test position j, real pairs only (keep.json);
#          2) Harness view, per filter: correct = the Harness exact_match field; changed = the filtered answer
#             strings differ; over ALL pairs N: Hurt, Repair, wrong-to-wrong (W), flip = changed/N,
#             Delta = (Repair - Hurt)/N; exact McNemar p; Benjamini-Hochberg over the 5 perturbation cells;
#             changed is decided after the Harness exact_match normalization (drop ",", "$", text up to "#### ", a
#             final "."; lower case), so "1,000" and "1000" are the same answer; both sides correct with different
#             normalized answers, or different correctness with identical normalized answers, stops the script; a filter output "[invalid]" (no answer found) is not an answer: a both-wrong change with an
#             [invalid] side is counted apart (W2-), not as wrong-to-wrong;
#          3) paper view: our primary extractor (first "####" number, else "the answer is N"), scorable pairs only
#             (both sides readable), same counts; and the same on the pairs scorable at BOTH budgets, so the budget
#             comparison uses one fixed set of pairs, with a paired bootstrap 95% CI for Delta(1024) - Delta(256)
#             (2,000 resamples of pairs, seed 0) and a Bonferroni-adjusted 99% CI over the 5 cells; a budget
#             effect is claimed only if the 99% CI excludes 0 (the 95% CI is reported as unadjusted); 4) pooled shares of changes (Hurt, Repair, W) over the 5 cells;
#          5) identity control: answer-change rate between the native run and the "none" task (same prompts, a
#             second run), which measures run-to-run noise.
# RESULT: per budget, a table "view | cell | N | flip | Hurt | Repair | W | Delta | pFDR", pooled shares, identity
#         line, and a 256 vs 1024 comparison per cell. How to read: if the flip rate is far above |Delta| and
#         Hurt is a minority of changes, the paper's main point holds in the Harness; if the Harness-view Delta
#         moves with the budget while the paper-view Delta does not, the budget distorts the Harness's paired
#         estimates too. All numbers are one model; no claim about other models.
# ARTIFACT RISKS: placeholder rows (questions without a pair of that type) are excluded by keep.json; vLLM batches
#         differ between runs, so the identity line is the noise floor for every flip rate.
import json, re, sys, glob
from math import comb
from transformers import AutoTokenizer
NATIVE = {int(b): d for b, d in (x.split("=") for x in sys.argv[1].split(","))}   # 256=/.../out256,1024=/.../out1024
PERT = {int(b): d for b, d in (x.split("=") for x in sys.argv[2].split(","))}     # 256=/.../pert256,1024=/.../pert1024
KEEP = json.load(open(sys.argv[3]))
TYPES = ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
FILTERS = ["strict-match", "flexible-extract"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except ValueError: return None
def unified(t):
    t = t or ""
    if "####" in t:
        m = HASH.findall(t)
        if m: return norm(m[0])
        tail = t.rsplit("####", 1)[-1]; fm = FB.search(tail) or FB.search(t)
        return norm(fm.group(1)) if fm else None
    fm = FB.search(t); return norm(fm.group(1)) if fm else None
def one(pattern, d):
    f = sorted(glob.glob(f"{d}/**/{pattern}", recursive=True))
    if len(f) != 1: sys.exit(f"STOP: expected exactly one {pattern} under {d}, found {len(f)}")
    return f[0]
def load(path):
    q = {}
    for l in open(path):
        r = json.loads(l); e = q.setdefault(r["doc_id"], {})
        if r["filter"] in e.get("seen", ()): sys.exit(f"STOP: duplicate record {r['doc_id']} {r['filter']} in {path}")
        e.setdefault("seen", set()).add(r["filter"])
        a = r["arguments"]; e["prompt"] = a["gen_args_0"]["arg_0"] if isinstance(a, dict) else a[0][0]
        e["ph"] = r.get("prompt_hash"); e["text"] = r["resps"][0][0]; e["gold"] = norm(r["target"].split("####")[-1])
        e["raw_" + r["filter"]] = r["filtered_resps"][0].strip(); e["em_" + r["filter"]] = float(r["exact_match"])
    if len(q) != 1319 or any(len(e["seen"]) != 2 for e in q.values()):
        sys.exit(f"STOP: {path}: {len(q)} doc_ids or a missing filter")
    for e in q.values(): e["uni"] = unified(e["text"])
    return q
def hkey(a):
    # the Harness exact_match normalization of gsm8k.yaml (regexes_to_ignore applied in order, then ignore_case)
    for pat in (",", r"\$", r"(?s).*#### ", r"\.$"): a = re.sub(pat, "", a)
    return a.lower()
def mcn(b, c):
    k = b + c; return 1.0 if k == 0 else min(1.0, 2 * sum(comb(k, i) for i in range(min(b, c) + 1)) / 2 ** k)
def bh(pv):
    m = len(pv); o = sorted(range(m), key=lambda i: pv[i]); adj = [0.0] * m; prev = 1.0
    for r in range(m - 1, -1, -1):
        i = o[r]; prev = min(prev, pv[i] * m / (r + 1)); adj[i] = prev
    return adj
summary = {}
from collections import defaultdict
scorable, side = defaultdict(set), {}
for b in sorted(NATIVE):
    nat = load(one("samples_gsm8k_*.jsonl", NATIVE[b]))
    runs = {t: load(one(f"samples_gsm8k_pert_{t}_*.jsonl", PERT[b])) for t in ["none"] + TYPES}
    bad = [j for j in range(1319) if runs["none"][j]["ph"] != nat[j]["ph"]]
    if bad: sys.exit(f"STOP: budget {b}: 'none' prompts differ from the native run for {len(bad)} questions, e.g. {bad[:5]}")
    for t in TYPES:
        bad = [j for j in KEEP[t] if runs[t][j]["prompt"].rsplit("Question:", 1)[0] != nat[j]["prompt"].rsplit("Question:", 1)[0]]
        if bad: sys.exit(f"STOP: budget {b}: few-shot part differs for {t} on {len(bad)} pairs, e.g. {bad[:5]}")
        long = [j for j in KEEP[t] if len(tok.encode(runs[t][j]["prompt"], add_special_tokens=False)) + b > 4096]
        if long: sys.exit(f"STOP: budget {b}: {len(long)} {t} prompts would be cut")
    print(f"\n===== budget {b}: checks passed (identity prompts equal the native run; few-shot parts equal for all pairs; no prompt cut)")
    idc = sum(runs["none"][j]["text"] != nat[j]["text"] for j in range(1319))
    idf = sum(runs["none"][j]["raw_flexible-extract"] != nat[j]["raw_flexible-extract"] for j in range(1319))
    print(f"  identity control (second run, same prompts): output text differs {idc}/1319; flexible answer differs {idf}/1319 ({100*idf/1319:.1f}%)")
    for view in FILTERS + ["paper"]:
        cells, pooled = [], [0, 0, 0]
        for t in TYPES:
            H = R = W = U = n = 0
            for j in KEEP[t]:
                o, p = nat[j], runs[t][j]
                if view == "paper":
                    if o["uni"] is None or p["uni"] is None: continue
                    co, cp, ch = o["uni"] == o["gold"], p["uni"] == p["gold"], o["uni"] != p["uni"]
                    unread = False
                    scorable[(b, t)].add(j)
                    side[(b, t, j)] = (co, cp, ch)
                else:
                    co, cp = o["em_" + view] == 1, p["em_" + view] == 1
                    ch = hkey(o["raw_" + view]) != hkey(p["raw_" + view])          # same normalization as exact_match
                    if co and cp and ch: sys.exit(f"STOP: {t} q{j}: both sides correct but normalized answers differ")
                    if co != cp and not ch: sys.exit(f"STOP: {t} q{j}: correctness differs but normalized answers are identical")
                    unread = "[invalid]" in (o["raw_" + view], p["raw_" + view])   # the filter found no answer
                n += 1; H += co and not cp; R += cp and not co
                if (not co) and (not cp) and ch:
                    if unread: U += 1
                    else: W += 1
            cells.append((t, len(KEEP[t]), n, H, R, W, U)); pooled[0] += H; pooled[1] += R; pooled[2] += W
        adj = bh([mcn(H, R) for _, _, _, H, R, _, _ in cells])
        label = f"Harness {view} (all pairs)" if view != "paper" else "paper rule (scorable pairs)"
        print(f"  --- {label}")
        print(f"  {'cell':24}{'N':>6}{'n':>6}{'flip':>7}{'Hurt':>6}{'Rep':>6}{'W2W':>6}{'W2-':>5}{'Delta':>8}{'pFDR':>8}")
        for (t, N, n, H, R, W, U), pf in zip(cells, adj):
            print(f"  {t:24}{N:6}{n:6}{100*(H+R+W+U)/n:6.1f}%{H:6}{R:6}{W:6}{U:5}{100*(R-H)/n:+8.1f}{pf:8.3f}{'*' if pf < 0.05 else ''}")
            summary[(b, view, t)] = (100 * (H + R + W + U) / n, 100 * (R - H) / n, pf)
        tot = sum(pooled)
        if view != "paper": print("  W2- = both wrong, answers differ, one side has no answer ([invalid]); kept out of W2W and pooled shares, counted in flip")
        print(f"  shares among classified changes {tot} (excluding W2-): Hurt {100*pooled[0]/tot:.1f}%  Repair {100*pooled[1]/tot:.1f}%  W2W {100*pooled[2]/tot:.1f}%")
        summary[(b, view, "pooled")] = tuple(round(100 * x / tot, 1) for x in pooled)
if len(NATIVE) == 2:
    b1, b2 = sorted(NATIVE)
    print(f"\n===== {b1} vs {b2} tokens: flip / Delta per cell")
    for view in FILTERS + ["paper"]:
        for t in TYPES:
            f1, d1, p1 = summary[(b1, view, t)]; f2, d2, p2 = summary[(b2, view, t)]
            print(f"  {view:17}{t:24} flip {f1:5.1f} -> {f2:5.1f}   Delta {d1:+5.1f} -> {d2:+5.1f}   pFDR {p1:.3f} -> {p2:.3f}")
        print(f"  {view:17}pooled Hurt/Repair/W2W {summary[(b1, view, 'pooled')]} -> {summary[(b2, view, 'pooled')]}")
    print("\n===== paper rule, pairs scorable at BOTH budgets (same pairs, so only the budget differs)")
    for t in TYPES:
        sh = sorted(scorable[(b1, t)] & scorable[(b2, t)]); out = []
        for b in (b1, b2):
            H = sum(side[(b, t, j)][0] and not side[(b, t, j)][1] for j in sh)
            R = sum(side[(b, t, j)][1] and not side[(b, t, j)][0] for j in sh)
            W = sum((not side[(b, t, j)][0]) and (not side[(b, t, j)][1]) and side[(b, t, j)][2] for j in sh)
            out.append(f"{b}: flip {100*(H+R+W)/len(sh):5.1f} Hurt {H:4} Rep {R:4} W2W {W:4} Delta {100*(R-H)/len(sh):+5.1f}")
        print(f"  {t:24} n {len(sh):5} | " + " | ".join(out))
        d = lambda b, j: int(side[(b, t, j)][1]) - int(side[(b, t, j)][0])     # +1 Repair, -1 Hurt, 0 otherwise
        rg = __import__("random").Random(0); bs = []
        for _ in range(2000):
            ss = [rg.choice(sh) for _ in sh]; bs.append(100 * sum(d(b2, j) - d(b1, j) for j in ss) / len(ss))
        bs.sort(); obs = 100 * sum(d(b2, j) - d(b1, j) for j in sh) / len(sh)
        print(f"  {'':24} Delta({b2}) - Delta({b1}) = {obs:+.1f}  paired bootstrap 95% CI [{bs[50]:+.1f}, {bs[1949]:+.1f}] (2,000 resamples of pairs, seed 0); Bonferroni over 5 cells, 99% CI [{bs[10]:+.1f}, {bs[1989]:+.1f}]")
