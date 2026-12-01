# WHY: A reviewer asks whether the paired analysis and its findings hold outside mathematical reasoning.
#      This runs the same paired design on a non-math reasoning set with gold answers: CommonsenseQA (validation, 1,221
#      five-choice questions), with the two perturbations of the paper that do not depend on the task.
# PROCESS: 1. Load CommonsenseQA validation from Hugging Face (public, no token needed).
#          2. For each question build: the original; irrelevant_context (one of the paper's 5 fixed sentences + space +
#             question); question_prefix (one of the paper's 2 prefixes that do not mention math + space + question);
#             and a control (the original asked a second time). The answer choices are never changed.
#          3. Call the model through run_api_model.py (same client, temperature 0, 512-token cap, seed 0, resume, fingerprint).
#             The prompt is the paper's prompt with "math problem / numeric answer" replaced by "multiple-choice question / letter".
#          4. Score: letter after #### (last one), else explicit "answer is X", else unreadable. Same four states, Hurt,
#             Repair, Ddir = Repair - Hurt, exact McNemar, BH over the 2 cells, full-sample bounds, shares, control.
#          5. Also report each cell WITHOUT the pairs where the inserted sentence shares a content word with the question
#             or choices (for example the "cat" sentence in a question about cats), because there it may not be irrelevant.
# RESULT: one table (2 rows + irrelevant_context again without the word-overlap pairs), how answers were read (with up to
#         10 fallback cases printed for checking), the shares line and the control line. Output file: csqa_<model>.jsonl.
# USAGE (Colab, after the Secrets cell):  !python nonmath_csqa.py pilot      then      !python nonmath_csqa.py run
#        `score` re-prints the table from the saved file without any API call.
# WHAT WOULD MAKE A NUMBER HERE AN ARTIFACT:
#   - CommonsenseQA is public and old: the model may have seen it. Some of its gold labels are disputed.
#   - "This is a math problem." is NOT used as a prefix here; only 2 of the paper's 3 prefixes apply.
#   - With 5 choices the answer space differs from open numeric answers, so the wrong-to-wrong share here cannot be
#     compared with the GSM8K share. The control line shows the change rate with no perturbation.
#   - No shared word does not prove the inserted sentence is irrelevant; the overlap filter is a sensitivity check only.
#   - This is one model, one dataset, two perturbations. It tests whether the analysis applies, not the paper's findings in general.
# VERIFIED vs ASSUMED: scoring, pairing and report were tested offline with a fake dataset and a fake API.
#   ASSUMED (cannot be tested offline): the Hugging Face field names (question, choices.label, choices.text, answerKey).
#   The pilot prints one full prompt and one output so this can be checked before the full run.
import argparse, hashlib, json, random, re, sys
import run_api_model as m
IRRELEVANT = ["It was a sunny day in the park.", "The cat sat quietly on the windowsill.", "The library was quiet in the afternoon.",
              "Music played softly in the background.", "A gentle breeze rustled the leaves."]            # copied from pipeline/perturbations.py
PREFIXES = ["Consider the following situation:", "Now solve the following:"]                               # the paper's prefixes minus the math one
PROMPT = ("Answer the following multiple-choice question. Show your reasoning, then write "
          "the letter of the final answer on a new line in the form `#### <letter>`.\n\n"
          "Question: {q}\n\nAnswer:")
PTS = ["irrelevant_context", "question_prefix"]
STOP = set("it was a in the on sat quietly softly played gentle day afternoon background".split())
H = re.compile(r"####[\s\*\(]*([A-E])\b"); FB = re.compile(r"(?i:final\s+answer|answer)\s*(?i:is|=|:)\s*\**\(?([A-E])(?=[\.\)\*:,]|\s*$)", re.M)   # letter must end the line or be followed by . ) * : ,
def extract(t):
    """Return (letter or None, readable)."""
    h = H.findall(t or "")
    if h: return h[-1], True
    f = FB.findall(t or "")
    return (f[-1], True) if f else (None, False)
def how(t): return "marker" if H.search(t or "") else ("fallback" if FB.search(t or "") else "unreadable")
def load(path=None):
    if path: rows = [json.loads(l) for l in open(path) if l.strip()]
    else:
        from datasets import load_dataset
        rows = list(load_dataset("tau/commonsense_qa", split="validation"))
    out = []
    for r in rows:
        ch = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        if r.get("answerKey") in list("ABCDE"): out.append({"id": r["id"], "q": r["question"], "ch": ch, "gold": r["answerKey"]})
    return out
def words(s): return set(re.findall(r"[a-z]{3,}", s.lower())) - STOP
def build(rows, limit=None):
    rng = random.Random(0); tasks = []; overlap = set()
    for r in rows[:limit] if limit else rows:
        full = lambda q: q + "\n" + r["ch"]; meta = {"qh": r["id"], "gold": r["gold"]}
        s, p = rng.choice(IRRELEVANT), rng.choice(PREFIXES)
        if words(s) & words(r["q"] + " " + r["ch"]): overlap.add(r["id"])
        tasks.append((f"orig|{r['id']}", full(r["q"]), {"kind": "orig", **meta}))
        tasks.append((f"pert|irrelevant_context|{r['id']}", full(s + " " + r["q"]), {"kind": "pert", "pert": "irrelevant_context", **meta}))
        tasks.append((f"pert|question_prefix|{r['id']}", full(p + " " + r["q"]), {"kind": "pert", "pert": "question_prefix", **meta}))
        tasks.append((f"ctrl|{r['id']}", full(r["q"]), {"kind": "ctrl", **meta}))
    return tasks, overlap
def cell(rows):
    N = len(rows); sc = [r for r in rows if r["orb"] and r["prb"]]; n = len(sc); lo = hi = 0
    Hh = sum(r["oc"] and not r["pc"] for r in sc); R = sum(r["pc"] and not r["oc"] for r in sc)
    W = sum((not r["oc"]) and (not r["pc"]) and r["oa"] != r["pa"] for r in sc)
    for r in rows:
        if r["orb"] and r["prb"]: v = int(r["pc"]) - int(r["oc"]); lo += v; hi += v
        elif r["orb"]: lo -= int(r["oc"]); hi += int(not r["oc"])
        elif r["prb"]: lo -= int(not r["pc"]); hi += int(r["pc"])
        else: lo -= 1; hi += 1
    return {"N": N, "n": n, "H": Hh, "R": R, "W": W, "p": m.mcn(Hh, R), "lo": 100 * lo / N if N else 0, "hi": 100 * hi / N if N else 0}
def score(out, tasks, overlap):
    recs = m.read_out(out); have = [recs[t[0]] for t in tasks if t[0] in recs]
    if len({r.get("sig") for r in have}) > 1: sys.exit("STOP: the output file mixes runs with different settings. Use a new --out file.")
    print(f"calls saved: {len(have)} of {len(tasks)}; model: {have[0]['model'] if have else None}; parameters: {have[0].get('params') if have else None}")
    if not have: return have
    E = {r["key"]: extract(r["text"]) for r in have}; orig = {r["qh"]: r for r in have if r["kind"] == "orig"}
    rd = [r for r in orig.values() if E[r["key"]][1]]
    print(f"original questions: {len(orig)}; readable {100*len(rd)/len(orig):.1f}%; accuracy among readable "
          f"{100*sum(E[r['key']][0] == r['gold'] for r in rd)/max(1, len(rd)):.1f}%; hit the 512-token cap "
          f"{100*sum(r['finish'] == 'length' for r in have)/len(have):.1f}% of all calls")
    hw = [how(r["text"]) for r in have]; fb = [r for r, h in zip(have, hw) if h == "fallback"]
    print(f"how answers were read: #### marker {hw.count('marker')}, fallback 'answer is X' {len(fb)}, unreadable {hw.count('unreadable')}")
    for r in fb[:10]: print(f"  FALLBACK read as {extract(r['text'])[0]}: ...{r['text'][-110:]!r}")
    if any(r.get("rt") for r in have): print("WARNING: this model spent hidden reasoning tokens; the 512-token cap is not comparable.")
    def pairs(sel):
        out = []
        for r in have:
            if sel(r) and r["qh"] in orig:
                (oa, orb), (pa, prb) = E[orig[r["qh"]]["key"]], E[r["key"]]
                out.append({"id": r["qh"], "oa": oa, "pa": pa, "orb": orb, "prb": prb, "oc": orb and oa == r["gold"], "pc": prb and pa == r["gold"]})
        return out
    cells = {pt: cell(pairs(lambda r, pt=pt: r["kind"] == "pert" and r["pert"] == pt)) for pt in PTS}
    adj = m.bh([cells[pt]["p"] for pt in PTS])
    print(f"\nCommonsenseQA (letter extractor; BH over the 2 cells)\n{'perturbation':34} {'N':>5} {'cov%':>5} {'n':>5} {'Hurt':>5} {'Rep':>5} {'Ddir':>6} {'p':>6} {'pFDR':>6}   full-sample bounds")
    def line(name, c, a=None):
        if not c["n"]: print(f"{name:34} {c['N']:5} no scorable pairs"); return
        print(f"{name:34} {c['N']:5} {100*c['n']/c['N']:5.1f} {c['n']:5} {100*c['H']/c['n']:5.1f} {100*c['R']/c['n']:5.1f} {100*(c['R']-c['H'])/c['n']:+6.1f} "
              f"{c['p']:6.3f} {('%6.3f' % a) if a is not None else '     -'}   [{c['lo']:+.1f}, {c['hi']:+.1f}]  (H={c['H']}, R={c['R']}, W={c['W']})")
    for pt, a in zip(PTS, adj): line(pt, cells[pt], a)
    line("irrelevant_context, no word overlap", cell([r for r in pairs(lambda r: r["kind"] == "pert" and r["pert"] == "irrelevant_context") if r["id"] not in overlap]))
    print(f"(pairs where the inserted sentence shares a content word with the question or choices: {len(overlap & set(orig))})")
    Hh = sum(c["H"] for c in cells.values()); R = sum(c["R"] for c in cells.values()); W = sum(c["W"] for c in cells.values()); T = Hh + R + W
    if T: print(f"shares of answer changes (n={T}): Hurt / Repair / wrong-to-wrong = {100*Hh/T:.1f} / {100*R/T:.1f} / {100*W/T:.1f}")
    c = cell(pairs(lambda r: r["kind"] == "ctrl"))
    if c["n"]: print(f"control (same question asked twice): n={c['n']}; answer changed {100*(c['H']+c['R']+c['W'])/c['n']:.1f}%; "
                     f"Hurt {100*c['H']/c['n']:.1f}; Repair {100*c['R']/c['n']:.1f}; Ddir {100*(c['R']-c['H'])/c['n']:+.1f}; p={c['p']:.3f}")
    return have
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["pilot", "run", "score"])
    p.add_argument("--model", default="gpt-4.1-mini"); p.add_argument("--out", default=None)
    p.add_argument("--data", default=None, help="optional local jsonl with the Hugging Face fields"); p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(); out = a.out or f"csqa_{a.model.replace('/', '_')}.jsonl"
    m.PROMPT = PROMPT                                           # run_api_model formats and fingerprints with this prompt
    rows = load(a.data); full, ov = build(rows); print(f"questions: {len(rows)}; planned calls: {len(full)}")
    if a.cmd == "pilot":
        tasks, _ = build(rows, limit=20); print("ONE FULL PROMPT:\n" + PROMPT.format(q=tasks[1][1]) + "\n" + "-" * 60)
        m.generate(tasks, out, a.model, a.workers); have = score(out, tasks, ov)
        if have:
            pt = sum(r["pt"] for r in have) / len(have); ct = sum(r["ct"] for r in have) / len(have); tin, tout = pt * len(full) / 1e6, ct * len(full) / 1e6
            print(f"\nper call: {pt:.0f} input, {ct:.0f} output tokens. Full run = {len(full)} calls = {tin:.2f}M input + {tout:.2f}M output tokens.")
            if a.model in m.PRICE: print(f"Projected cost: ${tin*m.PRICE[a.model][0] + tout*m.PRICE[a.model][1]:.2f} (check current prices).")
            print("ONE OUTPUT:\n" + have[1]["text"][-400:])
    elif a.cmd == "run": m.generate(full, out, a.model, a.workers); score(out, full, ov)
    else: score(out, full, ov)
