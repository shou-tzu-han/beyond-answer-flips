# WHY: The paper shows measurement problems in its own zero-shot pipeline. A reviewer asks whether the same problems
#      appear in a widely used framework. This script scores the LM Evaluation Harness GSM8K outputs (fixed version
#      0.4.13, native 5-shot prompt, native stop strings) at the native budget (256 tokens) and at 1024 tokens, under
#      the Harness's two filters and under the paper's unified extractor, on the SAME generations.
#      Questions: (1) under the native configuration, does the Harness misread answers? (2) does fixing the
#      extraction or raising the budget change accuracy by a meaningful amount?
# PROCESS: 0) checks before scoring (stop with an error if any fails): each budget folder holds exactly ONE
#             samples_gsm8k_*.jsonl and ONE results_*.json; 1,319 distinct doc_id, each with exactly one
#             strict-match and one flexible-extract record; the same doc_ids, questions (doc_hash) and prompts
#             (prompt_hash) at both budgets, so only the budget differs; no 5-shot prompt is cut: the vLLM
#             backend cuts the prompt from the left when prompt tokens + budget > max_model_len (verified in
#             0.4.13 utils.maybe_truncate), so a cut prompt would give the two budgets different inputs; print the installed lm_eval version, the
#             model_args, the task generation_kwargs, and the effective token limit (task/CLI max_gen_toks if
#             set, else model_args max_gen_toks, else the vLLM backend default 256, verified in 0.4.13 source);
#          1) read samples_gsm8k_*.jsonl (written by --log_samples; one record per question and filter, fields
#             verified in lm_eval 0.4.13 evaluator.py: doc_id, target, resps, filtered_resps, filter,
#             exact_match, doc_hash, prompt_hash; the file writer in loggers/evaluation_tracker.py stores
#             "arguments" as {"gen_args_0": {"arg_0": prompt, "arg_1": gen_kwargs}}, and the results file stores
#             model_args as a dict; both checked against the real 256-token run);
#          2) per question: response text, strict-match value, flexible-extract value, Harness exact_match per
#             filter, gold = number after "####" in target, unified = paper rule (number after the FIRST "####",
#             else "the answer is N"), all values normalized as the paper does (drop "," "$" and a final ".");
#             the filter output is kept as the raw string too: Harness accuracy is its OWN exact_match field
#             (string match), never recomputed; our numeric reading of the same string is reported separately,
#             and every question where the two disagree (e.g. "18.00" vs gold "18") is listed;
#          3) truncation proxy: the response re-tokenized with the model's tokenizer reaches the limit - 2
#             (the vLLM backend of the Harness does not log finish_reason, so this is an ESTIMATE, not
#             finish_reason=length); the maximum token count is printed as a check on the limit;
#          4) per (budget, rule): Harness native accuracy (exact_match), our numeric accuracy on the same filter
#             output, and coverage (output parses as a number); accuracy is over all 1,319 questions, unreadable
#             counts as wrong, as in the Harness; per budget: truncation rate; questions where flexible-extract and unified both
#             read a number but different numbers, with which one matches gold; list every such question, and every question that only one of the two rules can read, for a hand check
#             (sort each into: extraction error / no final answer given / neither rule reliable); the full text
#             of every listed case is saved to <budget folder>/disagreements_<budget>.jsonl;
#          5) across budgets: accuracy on questions readable by the unified rule at BOTH budgets (the paper's
#             shared-scorable comparison).
# RESULT: a table "budget | rule | readable | accuracy", a truncation line, a disagreement list, and a
#         shared-readable line. How to read: if Harness accuracy changes by under about 1 point when the budget
#         rises and the rules rarely disagree, the Harness default is NOT affected much, and the paper must say so;
#         a large change or many misreads means the problem also exists in the Harness configuration.
# ARTIFACT RISKS: truncation is estimated from token counts, not finish_reason; Harness accuracy is its own logged
#         exact_match (string match), and our numeric reading can differ from it on formats like "18.00" (listed);
#         one model only; original questions only, so this checks accuracy measurement, not the paired
#         four-state analysis.
import json, re, sys, glob
from transformers import AutoTokenizer
MODEL = "Qwen/Qwen2.5-7B-Instruct"
RUNS = [(int(b), d) for b, d in (x.split("=") for x in sys.argv[1:])]   # e.g. 256=/path/out256 1024=/path/out1024
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except ValueError: return None          # "[invalid]" and non-numbers are unreadable
def unified(t):
    t = t or ""
    if "####" in t:
        m = HASH.findall(t)
        if m: return norm(m[0])
        tail = t.rsplit("####", 1)[-1]; fm = FB.search(tail) or FB.search(t)
        return norm(fm.group(1)) if fm else None
    fm = FB.search(t); return norm(fm.group(1)) if fm else None
tok = AutoTokenizer.from_pretrained(MODEL)
def one(pattern, d):
    f = sorted(glob.glob(f"{d}/**/{pattern}", recursive=True))
    if len(f) != 1: sys.exit(f"STOP: expected exactly one {pattern} under {d}, found {len(f)}: {f}")
    return f[0]
res, hashes = {}, {}
for budget, d in RUNS:
    sf, rf = one("samples_gsm8k_*.jsonl", d), one("results_*.json", d)
    R = json.load(open(rf)); cfg = R.get("config", {}); tcfg = R.get("configs", {}).get("gsm8k", {})
    gk = dict(tcfg.get("generation_kwargs", {})); cli = cfg.get("gen_kwargs") or {}
    ma = cfg.get("model_args", "")          # a dict in 0.4.13 results files, a string in some versions
    def marg(k):
        if isinstance(ma, dict): return int(ma[k]) if k in ma else None
        mm = re.search(rf"{k}=(\d+)", str(ma)); return int(mm.group(1)) if mm else None
    eff = (cli.get("max_gen_toks") if isinstance(cli, dict) and "max_gen_toks" in cli else
           gk.get("max_gen_toks") or marg("max_gen_toks") or 256)
    print(f"\n===== budget {budget}: lm_eval {R.get('lm_eval_version')}  git {R.get('git_hash')}  transformers {R.get('transformers_version')}")
    print(f"  model_args: {ma}\n  task generation_kwargs: {gk}  CLI gen_kwargs: {cli}\n  effective token limit: {eff}"
          f"  num_fewshot: {tcfg.get('num_fewshot')}  fewshot_seed: {cfg.get('fewshot_seed')}")
    if int(eff) != budget: sys.exit(f"STOP: effective limit {eff} != folder budget {budget}")
    q, seen = {}, set()
    for l in open(sf):
        r = json.loads(l); i = r["doc_id"]; key = (i, r["filter"])
        if key in seen: sys.exit(f"STOP: duplicate record {key}")
        seen.add(key); e = q.setdefault(i, {})
        e["text"] = r["resps"][0][0]; e["gold"] = norm(r["target"].split("####")[-1])
        e["raw_" + r["filter"]] = r["filtered_resps"][0]; e[r["filter"]] = norm(r["filtered_resps"][0])
        e["em_" + r["filter"]] = r["exact_match"]; e["h"] = (r.get("doc_hash"), r.get("prompt_hash"))
        a = r["arguments"]                    # 0.4.13 saves {"gen_args_0": {"arg_0": prompt, "arg_1": gen_kwargs}}
        e["prompt"] = a["gen_args_0"]["arg_0"] if isinstance(a, dict) else a[0][0]
    bad = [i for i, e in q.items() if "em_strict-match" not in e or "em_flexible-extract" not in e]
    if len(q) != 1319 or bad: sys.exit(f"STOP: {len(q)} distinct doc_id (need 1319); {len(bad)} missing a filter")
    hashes[budget] = {i: e["h"] for i, e in q.items()}
    ml = marg("max_model_len")
    plen = {i: len(tok.encode(e["prompt"], add_special_tokens=False)) for i, e in q.items()}
    if ml:
        cut = [i for i, n in plen.items() if n + budget > ml]
        if cut: sys.exit(f"STOP: {len(cut)} prompts are cut at budget {budget} (max_model_len {ml}), e.g. q{cut[0]}")
    print(f"  prompt tokens: max {max(plen.values())}; none cut (max_model_len {ml if ml else 'model default'})")
    for e in q.values():
        e["unified"] = unified(e["text"]); e["ntok"] = len(tok.encode(e["text"], add_special_tokens=False))
    res[budget] = q
    N = len(q); trunc = sum(e["ntok"] >= budget - 2 for e in q.values())
    print(f"  file {sf.split('/')[-1]}: 1319 distinct questions, both filters present")
    print(f"  truncation (ESTIMATE from token count): {trunc} ({100*trunc/N:.1f}%)   mean tokens "
          f"{sum(e['ntok'] for e in q.values())/N:.0f}   max tokens {max(e['ntok'] for e in q.values())}")
    print(f"  {'rule':18}{'readable':>10}{'Harness acc':>13}{'our numeric acc':>17}")
    for rule in ("strict-match", "flexible-extract", "unified"):
        rd = sum(e[rule] is not None for e in q.values()); acc = sum(e[rule] is not None and e[rule] == e["gold"] for e in q.values())
        em = f"{100*sum(e['em_'+rule] for e in q.values())/N:.1f}%" if rule != "unified" else "-"
        print(f"  {rule:18}{100*rd/N:9.1f}%{em:>13}{100*acc/N:16.1f}%")
    for rule in ("strict-match", "flexible-extract"):
        mm = [(i, e) for i, e in sorted(q.items()) if bool(e["em_"+rule]) != (e[rule] is not None and e[rule] == e["gold"])]
        print(f"  {rule}: Harness string match and our numeric match disagree on {len(mm)} questions")
        for i, e in mm[:10]: print(f"    q{i} gold {e['gold']} Harness read {e['raw_'+rule]!r} Harness em {e['em_'+rule]}")
    dis = [(i, e) for i, e in sorted(q.items()) if e["flexible-extract"] is not None and e["unified"] is not None
           and e["flexible-extract"] != e["unified"]]
    fx = sum(e["flexible-extract"] == e["gold"] for _, e in dis); un = sum(e["unified"] == e["gold"] for _, e in dis)
    print(f"  flexible vs unified read different numbers: {len(dis)}  (flexible correct {fx}, unified correct {un})")
    only_u = sum(e["flexible-extract"] is None and e["unified"] is not None for e in q.values())
    only_f = sum(e["flexible-extract"] is not None and e["unified"] is None for e in q.values())
    print(f"  readable only by unified {only_u}; only by flexible {only_f}")
    for i, e in sorted(q.items()):
        if (e["flexible-extract"] is None) != (e["unified"] is None):
            print(f"    ONLY-ONE q{i} gold {e['gold']} flexible {e['flexible-extract']} unified {e['unified']} ntok {e['ntok']} | {e['text'][-160:]!r}")
    with open(f"{d}/disagreements_{budget}.jsonl", "w") as fo:     # full text of every case, for the hand check
        for i, e in sorted(q.items()):
            kind = ("DIFFER" if (i, e) in dis else "ONLY-ONE" if (e["flexible-extract"] is None) != (e["unified"] is None) else None)
            if kind: fo.write(json.dumps({"doc_id": i, "kind": kind, "gold": e["gold"], "strict": e["strict-match"],
                                          "flexible": e["flexible-extract"], "unified": e["unified"], "ntok": e["ntok"],
                                          "text": e["text"]}) + "\n")
    print(f"  full texts of these cases saved to {d}/disagreements_{budget}.jsonl")
    for i, e in dis:
        print(f"    DIFFER q{i} gold {e['gold']} flexible {e['flexible-extract']} unified {e['unified']} ntok {e['ntok']} | {e['text'][-160:]!r}")
if len(hashes) == 2:
    (b1, h1), (b2, h2) = sorted(hashes.items())
    if set(h1) != set(h2): sys.exit("STOP: the two budgets cover different doc_ids")
    diff = [i for i in h1 if h1[i] != h2[i]]
    if diff: sys.exit(f"STOP: {len(diff)} questions have a different question or prompt between budgets, e.g. {diff[:5]}")
    print("\ncheck: same 1319 doc_ids, questions and prompts at both budgets")
if len(res) == 2:
    (b1, q1), (b2, q2) = sorted(res.items())
    sh = [i for i in q1 if i in q2 and q1[i]["unified"] is not None and q2[i]["unified"] is not None]
    a1 = sum(q1[i]["unified"] == q1[i]["gold"] for i in sh); a2 = sum(q2[i]["unified"] == q2[i]["gold"] for i in sh)
    print(f"\nshared readable (unified, both budgets): {len(sh)}  accuracy {b1}: {100*a1/len(sh):.1f}%  {b2}: {100*a2/len(sh):.1f}%  change {100*(a2-a1)/len(sh):+.1f}")
    for rule in ("strict-match", "flexible-extract"):
        d = 100 * (sum(e["em_"+rule] for e in q2.values()) - sum(e["em_"+rule] for e in q1.values())) / len(q1)
        print(f"Harness {rule} native accuracy change {b1} -> {b2}: {d:+.1f} points")
