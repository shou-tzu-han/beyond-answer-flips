# WHY: Reviewers' strongest experimental concern is that all main results use a raw completion prompt, not the
#      chat template each instruct model was tuned with. This run regenerates the GSM8K paired experiment for
#      one model under BOTH formats in the same environment, so the four-state results (Hurt, Repair,
#      wrong-to-wrong, significant cells, coverage) can be compared between raw and chat on identical pairs.
# PROCESS: 1) load the 7,053 GSM8K pairs of the main runs (template_pairs.jsonl: none 1,319; name_swap 1,067;
#             number_paraphrase 963; irrelevant_context 1,319; question_prefix 1,319; sentence_reorder_light
#             1,066), built from data/pairs/gsm8k_perturbed.jsonl + data/additional_perturb/gsm8k_extra_perturbed.jsonl
#             skipping pert_fail rows (sha256 prefix 3f5fb7c24b41d257);
#          2) for each pair, generate BOTH sides (original and perturbed) under BOTH formats:
#             raw  = the Appendix F instruction as a raw completion prompt (vLLM adds BOS, as in the main runs);
#             chat = the same instruction as one user message in the tokenizer's chat template, rendered as
#                    text and tokenized with add_special_tokens=False (the rendered text already has BOS);
#             greedy (temperature 0, top_p 1), float16, max_tokens 512, max_model_len 4096, vLLM seed 0;
#          3) work in chunks of 500 pairs (2,000 prompts: 2 sides x 2 formats); write each chunk at once; on
#             restart, drop a partial last line, stop on duplicate records, drop pairs that have only one
#             format (they are regenerated), and skip pairs that have both formats, so a Colab disconnect loses at most one chunk; SMOKE must write to its own file;
#          4) store each side's text, finish_reason, token count, whether "####" appears, and two unified answers:
#             *_answer = the main runs' rule (FIRST marker number, as pipeline/regenerate_vllm.py stored it), the
#             primary analysis; *_answer_last = last parseable marker (GSM-Plus and chat-check rule); the extended
#             rule is applied later in the scoring script, on the stored text;
#          note: "none" pairs keep BOTH sides generated, as in the main runs; they are the identity control
#             (same input twice), and generating one side only would make their change rate zero by construction;
#          5) SMOKE=k runs only the first k pairs of each perturbation type and prints the end of a few outputs
#             per format, so prompt format and extraction can be checked before the full run;
#          6) stop vLLM at the end (only when started with setsid; see the last lines).
# RESULT: OUT (one JSON line per pair and format), and progress lines like
#           Qwen2.5-7B-Instruct: 7053 pairs; 0 done; 7053 to generate
#           chunk 1/15: 500 pairs, 2000 gens, 1.2 min | raw cap 0.5% unreadable 2.0% | chat cap 0.8% unreadable 3.1%
#           done: raw  unified coverage 97.9%  base acc (none, original) 89.4%
#                 chat unified coverage ...
#         How to read: raw numbers should be close to the paper's main run for this model (Table 1, 512 rows);
#         a large gap means the environment differs and must be reported before comparing raw and chat.
# DRY-RUN NOTES (verified vs assumed):
#   verified: pair counts and file (built here from the repository files); instruction text, float16,
#             temperature 0, top_p 1, 512 tokens, max_model_len 4096 copied from pipeline/regenerate_vllm.py;
#             unified extractor copied from analysis/gsmplus_stats.py; chat rendering + add_special_tokens=False
#             worked for Mistral-7B in the 100-question check on Colab (vLLM 0.31.0, Transformers 5.17.0);
#             chunking, resume, and summary code ran here with DRYRUN=1 on fake outputs.
#   assumed:  Llama-3 and Qwen2.5 chat templates render with add_generation_prompt=True as for Mistral (to be
#             checked in the SMOKE run: the printed prompt head shows the template); Llama-3 is gated, so the
#             HF token must have access; Qwen2.5's template inserts its default system message when none is
#             given, which is the official behavior and is kept.
#   artifact risks stated up front: the unified extractor was designed on raw outputs; chat outputs may use new
#             answer formats (as Mistral's "#### #8 <answer>"), so coverage differences can be extraction
#             artifacts, which is why text is stored and an extended rule is reported as a sensitivity analysis.
import json, os, re, sys, signal, time
from pathlib import Path
MODEL, PAIRS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
CAP, CHUNK = 512, 500
SMOKE = int(os.environ.get("SMOKE", "0")); DRY = os.environ.get("DRYRUN") == "1"
# keep smoke and full outputs apart: a smoke file in the full run would be resumed as finished pairs
if SMOKE and not OUT.name.startswith("smoke_"): sys.exit("STOP: SMOKE runs must write to a file named smoke_*")
if not SMOKE and OUT.name.startswith("smoke_"): sys.exit("STOP: the full run must not write to a smoke_* file")
INSTR = ("Solve the following math problem. Show your reasoning, then write "
         "the final numeric answer on a new line in the form `#### <answer>`.\n\n"
         "Problem: {q}\n\nSolution:")
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except ValueError: return t or None
def unified(t, which):
    # which="first": the main runs' rule (pipeline/regenerate_vllm.py stored the FIRST "####" number, and
    #                analysis/unified_extraction.py used that stored answer); which="last": the rule of
    #                analysis/gsmplus_stats.py and the chat-template check (last parseable marker).
    #                Both then fall back to an explicit "the answer is N" statement, else unreadable.
    t = t or ""
    if "####" in t:
        m = HASH.findall(t)
        if m: return norm(m[0] if which == "first" else m[-1])
        tail = t.rsplit("####", 1)[-1]; fm = FB.search(tail) or FB.search(t)
        return norm(fm.group(1)) if fm else None
    fm = FB.search(t); return norm(fm.group(1)) if fm else None

pairs = [json.loads(l) for l in open(PAIRS) if l.strip()]
if SMOKE:
    seen = {}; sel = []
    for r in pairs:
        if seen.get(r["pert_type"], 0) < SMOKE: sel.append(r); seen[r["pert_type"]] = seen.get(r["pert_type"], 0) + 1
    pairs = sel
done = set()
if OUT.exists():
    raw = OUT.read_bytes()
    if raw and not raw.endswith(b"\n"):           # a write cut off mid-line: drop the partial last line
        OUT.write_bytes(raw[:raw.rfind(b"\n") + 1]); print("dropped a partial last line from", OUT)
    lines = [l for l in open(OUT) if l.strip()]; seen = {}
    for l in lines:
        r = json.loads(l); seen[(r["key"], r["format"])] = seen.get((r["key"], r["format"]), 0) + 1
    dup = [k for k, v in seen.items() if v > 1]
    if dup: sys.exit(f"STOP: {len(dup)} (key, format) records appear more than once in {OUT}; fix the file before resuming")
    done = {k for (k, f) in seen if (k, "raw") in seen and (k, "chat") in seen}
    keep = [l for l in lines if json.loads(l)["key"] in done]
    if len(keep) < len(lines):                     # a pair with only one format: drop it and regenerate both
        open(OUT, "w").writelines(keep); print(f"dropped {len(lines)-len(keep)} records of pairs missing one format")
todo = [r for r in pairs if r["key"] not in done]
print(f"{MODEL}: {len(pairs)} pairs; {len(done)} done; {len(todo)} to generate", flush=True)

if todo and not DRY:
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=CAP)
    def prompt(fmt, q):
        text = INSTR.format(q=q)
        if fmt == "raw": return text
        rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return {"prompt_token_ids": tok.encode(rendered, add_special_tokens=False)}
    if SMOKE:
        r0 = todo[0]
        print("chat prompt head:", repr(tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=r0["q"])}], tokenize=False, add_generation_prompt=True)[:300]))
        print("chat prompt tail:", repr(tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=r0["q"])}], tokenize=False, add_generation_prompt=True)[-80:]))
def generate(batch):
    jobs = [(fmt, side, r) for r in batch for fmt in ("raw", "chat") for side in ("q", "q_pert")]
    if DRY:
        return [("Step 1 ... #### " + str(r["label"]), "stop", 40) for fmt, side, r in jobs], jobs
    res = llm.generate([prompt(fmt, r[side]) for fmt, side, r in jobs], sp, use_tqdm=False)
    return [(o.outputs[0].text, o.outputs[0].finish_reason, len(o.outputs[0].token_ids)) for o in res], jobs

nch = (len(todo) + CHUNK - 1) // CHUNK
with open(OUT, "a") as fo:
    for ci in range(nch):
        batch = todo[ci * CHUNK:(ci + 1) * CHUNK]; t0 = time.time()
        outs, jobs = generate(batch)
        recs = {}
        for (fmt, side, r), (text, fr, nt) in zip(jobs, outs):
            rec = recs.setdefault((r["key"], fmt), {"key": r["key"], "pair_id": r["pair_id"], "model": MODEL, "format": fmt,
                                                    "perturbation_type": r["pert_type"], "gold_answer": norm(r["label"]), "max_new_tokens": CAP})
            s = "original" if side == "q" else "perturbed"
            rec.update({f"{s}_generation": text, f"{s}_finish_reason": fr, f"{s}_n_tokens": nt,
                        f"{s}_answer": unified(text, "first"), f"{s}_answer_last": unified(text, "last"),
                        f"{s}_marker": "####" in text})
        for rec in recs.values(): fo.write(json.dumps(rec) + "\n")
        fo.flush()
        msg = []
        for fmt in ("raw", "chat"):
            rs = [v for (k, f), v in recs.items() if f == fmt]; n = 2 * len(rs)
            cap = sum((v["original_finish_reason"] == "length") + (v["perturbed_finish_reason"] == "length") for v in rs)
            un = sum((v["original_answer"] is None) + (v["perturbed_answer"] is None) for v in rs)
            msg.append(f"{fmt} cap {100*cap/n:.1f}% unreadable {100*un/n:.1f}%")
        print(f"chunk {ci+1}/{nch}: {len(batch)} pairs, {4*len(batch)} gens, {(time.time()-t0)/60:.1f} min | " + " | ".join(msg), flush=True)
        if SMOKE and ci == 0:
            for v in list(recs.values())[:6]:
                print(f"  [{v['format']} {v['perturbation_type']}] answer {v['original_answer']} gold {v['gold_answer']} "
                      f"finish {v['original_finish_reason']} | ...{v['original_generation'][-120:]!r}")

rows = [json.loads(l) for l in open(OUT) if l.strip()]
# generation coverage = readable sides / all sides; paired coverage = pairs readable on both sides (Table 2's
# "Cov."); marker-present paired = both sides emit "####" (the paper's marker-only subset rule).
for fmt in ("raw", "chat"):
    rs = [r for r in rows if r["format"] == fmt]; n = len(rs)
    gen = sum((r["original_answer"] is not None) + (r["perturbed_answer"] is not None) for r in rs) / max(1, 2 * n)
    pc = sum(r["original_answer"] is not None and r["perturbed_answer"] is not None for r in rs) / max(1, n)
    mk = sum(r["original_marker"] and r["perturbed_marker"] for r in rs) / max(1, n)
    fl = sum(r["original_answer"] != r["original_answer_last"] or r["perturbed_answer"] != r["perturbed_answer_last"] for r in rs)
    base = [r for r in rs if r["perturbation_type"] == "none"]
    acc = sum(r["original_answer"] == r["gold_answer"] for r in base)
    print(f"done: {fmt:4} pairs {n}  generation cov {100*gen:.1f}%  paired cov {100*pc:.1f}%  marker-present paired {100*mk:.1f}%  "
          f"base acc (none, original) {100*acc/max(1,len(base)):.1f}%  pairs where first/last marker rules differ {fl}")
try:
    import vllm, transformers; ver = {"vllm": vllm.__version__, "transformers": transformers.__version__}
except Exception: ver = {"vllm": "n/a (dry run)", "transformers": "n/a (dry run)"}
ver.update({"model": MODEL, "run": "dry run" if DRY else ("smoke" if SMOKE else "full"), "seed": 0, "max_tokens": CAP})
json.dump(ver, open(str(OUT) + ".config.json", "w"), indent=1); print("run record:", ver)
sys.stdout.flush()
# Stop vLLM workers after all files are written: only when this script leads its own session (setsid), so
# its process group holds just this script and its vLLM workers, not the notebook.
if todo and not DRY:
    if os.getsid(0) == os.getpid(): os.killpg(os.getpgrp(), signal.SIGKILL)
    else: print("not started with setsid: vLLM workers left running; restart the runtime to free the GPU")
