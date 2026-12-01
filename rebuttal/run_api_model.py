# WHY: Reviewers ask how the results look for a model with higher base accuracy and from another family.
#      This runs one OpenAI chat model on the SAME GSM8K pairs as the paper and scores it with the SAME extractor.
# PROCESS:
#   pilot : 20 problems (about 115 calls). Prints accuracy, tokens per call and the projected tokens and cost of the full run.
#   run   : all calls, in parallel, saved after every call. Safe to stop and start again (it skips calls already saved).
#           - original   : each of the 1,319 problems once
#           - perturbed  : each valid pair once (name_swap 1,067; number_paraphrase 963; irrelevant_context 1,319;
#                          question_prefix 1,319; sentence_reorder_light 1,066)
#           - control    : each original a second time, to measure how much the API changes its answer with no perturbation
#           Total 8,372 calls. Prompt, greedy decoding (temperature 0) and the 512-token cap are the paper's.
#   score : unified extractor (number after ####, else explicit "the answer is N", else unreadable), four states per pair,
#           exact McNemar, Benjamini-Hochberg over this model's 5 cells, pooled Hurt/Repair/wrong-to-wrong shares,
#           legacy rule, full-sample bounds, and the no-perturbation control.
#   selftest : recomputes Qwen2.5-7B from data/scored_export.csv with the same scoring code (no API). Must match the paper.
# RESULT: `score` prints one line per perturbation and one "shares" line. Read Ddir (Repair minus Hurt, in points) and pFDR.
#         The control line must be small next to the perturbation lines, or the result is API noise and cannot be used.
# DRY-RUN NOTES
#   Verified here (no API): pair loading and counts; the scoring and statistics code reproduces the paper's Qwen2.5-7B
#     numbers through `selftest`; the run loop, parallel saving and resume were tested with a fake API.
#     The extractor copy gives the same answer as the repository's on all 39,570 stored generations in data/budget_regen.
#   Assumed (first checked by `pilot`): your OpenAI key works; the model name exists; the price table below
#     (my figures; check the OpenAI pricing page).
#   Parameters are settled by ONE test call before the run and never change after that. A model that refuses
#     temperature 0 stops the run. Every saved call records its parameters, and a file made with other settings is refused.
#   Differences from the paper's open-model runs: the API has no raw-completion mode, so the prompt is sent as one user
#     message (the paper's chat-template arm); the API is not fully deterministic even at temperature 0 (hence the control).
import argparse, collections, csv, hashlib, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

PROMPT = ("Solve the following math problem. Show your reasoning, then write "
          "the final numeric answer on a new line in the form `#### <answer>`.\n\n"
          "Problem: {q}\n\nSolution:")
PTS = ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40),
         "gpt-4o": (2.50, 10.00), "gpt-4.1": (2.00, 8.00), "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79)}          # USD per 1M input / output tokens

# ---------- scoring: copied from analysis/unified_extraction.py ----------
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except (ValueError, TypeError): return t.strip() or None
def unified(text):
    """(answer, strict_ok, robust_ok): strict = number after ####; robust = strict or explicit final-answer form."""
    t = text or ""
    if "####" in t:
        m = HASH.findall(t); a = norm(m[-1]) if m else None
        if a is None:
            fm = FB.search(t.rsplit("####", 1)[-1]) or FB.search(t)
            if fm: return norm(fm.group(1)), True, True
        return a, True, a is not None
    m = FB.search(t)
    return (norm(m.group(1)), False, True) if m else (None, False, False)
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n))
def bh(pv):
    m = len(pv); idx = sorted(range(m), key=lambda i: pv[i]); adj = [0.0] * m; prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = idx[rank]; prev = min(prev, pv[i] * m / (rank + 1)); adj[i] = prev
    return adj

# ---------- statistics on scored pairs ----------
# a scored pair is a dict: pert, oa, pa, gold, o_rob, p_rob, o_str, p_str
def report(pairs, title):
    for r in pairs:
        r["oc"] = r["o_rob"] and r["oa"] is not None and r["oa"] == r["gold"]
        r["pc"] = r["p_rob"] and r["pa"] is not None and r["pa"] == r["gold"]
    print(f"\n{title}")
    print(f"{'perturbation':24} {'N':>5} {'cov%':>5} {'n':>5} {'SC':>5} {'SW':>5} {'Hurt':>5} {'Rep':>5} {'Ddir':>6} {'pFDR':>6}   "
          f"{'legacy Ddir':>11} {'p':>6}   full-sample bounds")
    stats, pv, pvl = [], [], []
    for pt in PTS:
        rows = [r for r in pairs if r["pert"] == pt]; N = len(rows)
        if not N: continue
        sc = [r for r in rows if r["o_rob"] and r["p_rob"]]; n = len(sc)
        SC = sum(r["oc"] and r["pc"] for r in sc); SW = sum(not r["oc"] and not r["pc"] for r in sc)
        H = sum(r["oc"] and not r["pc"] for r in sc); R = sum(not r["oc"] and r["pc"] for r in sc)
        lo = hi = 0                                      # every unreadable side may be correct or wrong
        for r in rows:
            if r["o_rob"] and r["p_rob"]: v = int(r["pc"]) - int(r["oc"]); lo += v; hi += v
            elif r["o_rob"]: lo -= int(r["oc"]); hi += int(not r["oc"])
            elif r["p_rob"]: lo -= int(not r["pc"]); hi += int(r["pc"])
            else: lo -= 1; hi += 1
        lo_c = lambda r, s: r[s + "_str"] and r[s + "a"] is not None and r[s + "a"] == r["gold"]   # legacy: no marker = wrong
        HL = sum(lo_c(r, "o") and not lo_c(r, "p") for r in rows); RL = sum(not lo_c(r, "o") and lo_c(r, "p") for r in rows)
        stats.append((pt, N, n, SC, SW, H, R, HL, RL, lo, hi)); pv.append(mcn(H, R)); pvl.append(mcn(HL, RL))
    adj, adjl = bh(pv), bh(pvl)
    for (pt, N, n, SC, SW, H, R, HL, RL, lo, hi), pa, pl in zip(stats, adj, adjl):
        print(f"{pt:24} {N:5} {100*n/N:5.1f} {n:5} {100*SC/n:5.1f} {100*SW/n:5.1f} {100*H/n:5.1f} {100*R/n:5.1f} "
              f"{100*(R-H)/n:+6.1f} {pa:6.3f}{'*' if pa < 0.05 else ' '}  {100*(RL-HL)/N:+11.1f} {pl:6.3f}{'*' if pl < 0.05 else ' '}"
              f"  [{100*lo/N:+.1f}, {100*hi/N:+.1f}]")
    c = collections.Counter()
    for r in pairs:
        if not (r["o_rob"] and r["p_rob"]): continue
        if r["oc"] and not r["pc"]: c["H"] += 1
        elif r["pc"] and not r["oc"]: c["R"] += 1
        elif not r["oc"] and not r["pc"] and r["oa"] != r["pa"]: c["W"] += 1
    T = c["H"] + c["R"] + c["W"]
    if T: print(f"shares of answer changes (n={T}): Hurt / Repair / wrong-to-wrong = "
                f"{100*c['H']/T:.1f} / {100*c['R']/T:.1f} / {100*c['W']/T:.1f}")

# ---------- data ----------
def qh(q): return hashlib.md5(q.encode()).hexdigest()[:12]
def load_pairs(d):
    d = Path(d); out = []
    for tag, name in [("main", "gsm8k_perturbed.jsonl"), ("extra", "gsm8k_extra_perturbed.jsonl")]:
        hits = list(d.rglob(name))
        if not hits: sys.exit(f"Cannot find {name} under {d.resolve()}. Upload it or pass --pairs-dir.")
        for l in open(hits[0]):
            if l.strip():
                r = json.loads(l); r["tag"] = tag; out.append(r)
    return out
def build_tasks(rows, limit=None, perts=None, ctrl=True):
    probs = {}
    for r in rows:
        if r["pert_type"] == "none": probs[qh(r["q"])] = (r["q"], str(r["label"]))
    keep = list(probs)[:limit] if limit else list(probs); ks = set(keep); tasks = []
    for h in keep:
        tasks.append((f"orig|{h}", probs[h][0], {"kind": "orig", "qh": h, "gold": probs[h][1]}))
    for r in rows:
        h = qh(r["q"])
        if r["pert_type"] in (perts or PTS) and not r.get("pert_fail") and h in ks:
            tasks.append((f"pert|{r['tag']}|{r['id']}", r["q_pert"],
                          {"kind": "pert", "pert": r["pert_type"], "qh": h, "gold": str(r["label"])}))
    for h in (keep if ctrl else []):
        tasks.append((f"ctrl|{h}", probs[h][0], {"kind": "ctrl", "qh": h, "gold": probs[h][1]}))
    return tasks
def sig(model, kw):
    """Fingerprint of everything that defines a run: model, prompt text and decoding parameters."""
    return hashlib.md5(json.dumps([model, PROMPT, sorted(kw.items())]).encode()).hexdigest()[:10]
def read_out(path, want_sig=None):
    recs, other = {}, 0
    if Path(path).exists():
        for l in open(path):
            try: r = json.loads(l)
            except Exception: continue
            if want_sig and r.get("sig") != want_sig: other += 1; continue
            recs[r["key"]] = r
    if other: sys.exit(f"STOP: {path} holds {other} calls made with a different model, prompt or parameters. Use a new --out file.")
    return recs

# ---------- API ----------
class Api:
    def __init__(self, model):
        self.model, self.kw = model, {"temperature": 0, "max_tokens": 512, "seed": 0}
        if os.environ.get("FAKE_API"): self.client = None; return
        from openai import OpenAI
        if not os.environ.get("OPENAI_API_KEY"): sys.exit("OPENAI_API_KEY is not set. Run the Colab Secrets cell first.")
        self.client = OpenAI()                                  # reads OPENAI_API_KEY and, if set, OPENAI_BASE_URL (other OpenAI-compatible hosts)
        self.extra = json.loads(os.environ.get("API_EXTRA_BODY", "null"))   # e.g. pin one hosting provider on OpenRouter
        if self.extra: print(f"extra request body: {self.extra}")
        # One test call, before any thread starts, settles the parameters. After this they never change.
        for _ in range(4):
            try:
                self.client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say OK."}], extra_body=self.extra, **self.kw); break
            except Exception as e:
                msg = str(e)
                if "max_completion_tokens" in msg and "max_tokens" in self.kw:
                    self.kw["max_completion_tokens"] = self.kw.pop("max_tokens"); print("NOTE: this model uses max_completion_tokens (still 512).")
                elif "seed" in msg and "seed" in self.kw: self.kw.pop("seed"); print("NOTE: this model does not accept seed; it is dropped.")
                elif "temperature" in msg:
                    sys.exit("STOP: this model does not accept temperature 0, so it is not comparable with the paper. Choose another model.")
                else: sys.exit(f"STOP: {msg[:300]}")
        print(f"parameters fixed for this run: {self.kw}")
    def call(self, q):
        if self.client is None:                                   # offline test only
            n = sum(map(ord, q)) % 97
            return {"text": f"Work.\n#### {n}" if n % 9 else "The answer is unclear", "finish": "stop", "pt": 100, "ct": 50, "rt": 0}
        for attempt in range(7):
            try:
                r = self.client.chat.completions.create(model=self.model,
                        messages=[{"role": "user", "content": PROMPT.format(q=q)}], extra_body=self.extra, **self.kw)
                u = r.usage; d = getattr(u, "completion_tokens_details", None)
                return {"text": r.choices[0].message.content or "", "finish": r.choices[0].finish_reason,
                        "pt": u.prompt_tokens, "ct": u.completion_tokens, "rt": getattr(d, "reasoning_tokens", 0) or 0,
                        "api_model": getattr(r, "model", None), "fp": getattr(r, "system_fingerprint", None), "provider": getattr(r, "provider", None)}   # exact model version the API answered with
            except Exception as e:
                msg = str(e)
                if any(s in msg for s in ["invalid_api_key", "insufficient_quota", "model_not_found", "does not exist"]):
                    sys.exit(f"STOP: {msg[:300]}")
                time.sleep(min(60, 2 ** attempt))
        return None
def generate(tasks, out, model, workers):
    api = Api(model); s = sig(model, api.kw)
    done = read_out(out, s); todo = [t for t in tasks if t[0] not in done]
    print(f"{len(tasks)} calls planned; {len(tasks)-len(todo)} already saved; {len(todo)} to run -> {out}")
    if not todo: return
    lock, t0, cnt = threading.Lock(), time.time(), [0, 0]
    with open(out, "a") as fo:
        def work(t):
            key, q, meta = t; g = api.call(q)
            with lock:
                if g is None: cnt[1] += 1; return
                fo.write(json.dumps({"key": key, "model": model, "sig": s, "params": api.kw, **meta, **g}) + "\n"); fo.flush(); cnt[0] += 1
                if cnt[0] % 500 == 0: print(f"  {cnt[0]}/{len(todo)} saved, {time.time()-t0:.0f}s")
        with ThreadPoolExecutor(workers) as ex: list(ex.map(work, todo))
    print(f"saved {cnt[0]}, failed {cnt[1]} (run the same command again to retry failed calls), {time.time()-t0:.0f}s")

def score(out, tasks):
    recs = read_out(out); want = {t[0] for t in tasks}; have = [recs[k] for k in want if k in recs]
    sigs = {r.get("sig") for r in have}
    if len(sigs) > 1: sys.exit("STOP: the output file mixes runs with different settings. Use a new --out file.")
    print(f"calls saved: {len(have)} of {len(want)}; parameters: {have[0].get('params') if have else None}")
    S = {r["key"]: unified(r["text"]) for r in have}
    orig = {r["qh"]: r for r in have if r["kind"] == "orig"}
    ob = [S[r["key"]] for r in orig.values()]; rob = [(a, r) for (a, s, ro), r in zip(ob, orig.values()) if ro]
    if rob: print(f"original problems: {len(orig)}; readable {100*len(rob)/len(orig):.1f}%; "
                  f"accuracy among readable {100*sum(a == norm(r['gold']) for a, r in rob)/len(rob):.1f}%; "
                  f"hit the 512-token cap {100*sum(r['finish'] == 'length' for r in have)/len(have):.1f}% of all calls")
    if any(r.get("rt") for r in have): print("WARNING: this model spent hidden reasoning tokens; the 512-token cap is not comparable.")
    def pair(o, p, pert):
        (oa, os_, orb), (pa, ps, prb) = S[o["key"]], S[p["key"]]
        return {"pert": pert, "oa": oa, "pa": pa, "gold": norm(p["gold"]), "o_rob": orb, "p_rob": prb, "o_str": os_, "p_str": ps}
    pairs = [pair(orig[r["qh"]], r, r["pert"]) for r in have if r["kind"] == "pert" and r["qh"] in orig]
    report(pairs, f"GSM8K, {have[0]['model'] if have else ''} (unified extractor; BH over this model's 5 cells)")
    ctrl = [pair(orig[r["qh"]], r, "ctrl") for r in have if r["kind"] == "ctrl" and r["qh"] in orig]
    for r in ctrl:
        r["oc"] = r["o_rob"] and r["oa"] == r["gold"]; r["pc"] = r["p_rob"] and r["pa"] == r["gold"]
    sc = [r for r in ctrl if r["o_rob"] and r["p_rob"]]
    if sc:
        H = sum(r["oc"] and not r["pc"] for r in sc); R = sum(not r["oc"] and r["pc"] for r in sc)
        print(f"control (same problem asked twice, no perturbation): n={len(sc)}; answer changed {100*sum(r['oa'] != r['pa'] for r in sc)/len(sc):.1f}%; "
              f"Hurt {100*H/len(sc):.1f}; Repair {100*R/len(sc):.1f}; Ddir {100*(R-H)/len(sc):+.1f}; p={mcn(H, R):.3f}")
    return have

def selftest(path):
    rows = [r for r in csv.DictReader(open(path)) if r["dataset"] == "GSM8K" and r["model"] == "Qwen2.5-7B-Instruct" and r["pert"] in PTS]
    pairs = [{"pert": r["pert"], "oa": r["o_ans"] or None, "pa": r["p_ans"] or None, "gold": r["o_gold"],
              "o_rob": r["o_robust"] == "1", "p_rob": r["p_robust"] == "1", "o_str": r["o_strict"] == "1", "p_str": r["p_strict"] == "1"} for r in rows]
    report(pairs, "SELFTEST Qwen2.5-7B from scored_export.csv. Paper: reorder Ddir -6.0, prefix -2.5, shares 50.4 / 25.9 / 23.6, reorder bounds [-7.2, -4.3]")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pilot", "run", "score", "selftest"])
    p.add_argument("--model", default="gpt-4.1-mini"); p.add_argument("--pairs-dir", default=".")
    p.add_argument("--out", default=None); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--export", default="data/scored_export.csv")
    p.add_argument("--perts", default=None, help="comma list of perturbations to run; default = all five")
    p.add_argument("--no-ctrl", action="store_true", help="skip the repeated-original control calls")
    a = p.parse_args()
    if a.cmd == "selftest": selftest(a.export); sys.exit()
    out = a.out or f"api_{a.model.replace('/', '_')}.jsonl"
    rows = load_pairs(a.pairs_dir); sel = a.perts.split(",") if a.perts else None
    if sel and set(sel) - set(PTS): sys.exit(f"unknown perturbation in --perts; choose from {PTS}")
    full = build_tasks(rows, perts=sel, ctrl=not a.no_ctrl)
    if a.cmd == "pilot":
        tasks = build_tasks(rows, limit=20, perts=sel, ctrl=not a.no_ctrl); generate(tasks, out, a.model, a.workers); have = score(out, tasks)
        if have:
            pt = sum(r["pt"] for r in have) / len(have); ct = sum(r["ct"] for r in have) / len(have)
            tin, tout = pt * len(full) / 1e6, ct * len(full) / 1e6
            print(f"\nper call: {pt:.0f} input tokens, {ct:.0f} output tokens. Full run = {len(full)} calls = {tin:.2f}M input + {tout:.2f}M output tokens.")
            if a.model in PRICE: print(f"Projected cost at ${PRICE[a.model][0]}/{PRICE[a.model][1]} per 1M: ${tin*PRICE[a.model][0] + tout*PRICE[a.model][1]:.2f} (check current prices).")
            else: print("No price stored for this model: multiply the token totals by its prices on the OpenAI pricing page.")
            print("Sample output:\n" + have[0]["text"][-300:])
    elif a.cmd == "run": generate(full, out, a.model, a.workers); score(out, full)
    else: score(out, full)
