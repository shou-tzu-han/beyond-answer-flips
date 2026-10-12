# WHY: The 4,096-token Qwen3 run leaves 145 reordering generations unscorable (budget reached), with an
#      asymmetry (59 vs 20 pairs). Regenerating only the capped sides mixes two runs, and greedy decoding
#      diverges across runs on this stack, so that mixed cell is not clean. This script regenerates the WHOLE
#      sentence_reorder_light cell (both sides of all 1,066 pairs) at 16,384 tokens in ONE run, so the
#      16k condition is self-contained and can be placed next to the 4,096 cell.
# PROCESS: 1) load the 1,066 reorder pairs (original and perturbed text) and the validity labels;
#          2) generate both sides of every pair with the identical prompt, chat template and greedy decoding,
#             max_tokens 16,384, max_model_len 17,408, in chunks of 100 pairs written to Drive at once;
#             a rerun skips finished pairs;
#          3) score with readings A and B; four-state counts on scorable pairs for all pairs and for the
#             Y / N / U subsets; exact McNemar p; cap-hit counts per side; the same for the 4,096 run so
#             both conditions print side by side;
#          4) stop vLLM.
# RESULT: OUT file (same field names as qwen3_full.jsonl) and a printed table like
#           condition  subset  pairs  cov%  n   SC   SW  Hurt  Rep   net    p      cap orig / pert
#           4096       all     1066   87.1  928 ...   22   1   -2.3  ...     51 / 94
#           16384      all     1066   ...
#           4096       Y       1006 ...
#           16384      Y       ...
#           (N and U rows)
#         How to read: compare the 16384 row with the 4096 row of the same subset. Coverage should rise;
#         whether Hurt/Repair and net change says how much the 4,096 result depended on the budget. Because
#         greedy decoding diverges across runs, the 16k row is an independent condition, not the 4k run
#         continued; the within-run comparison (original vs perturbed in the same run) is what the cell measures.
#
# DRY-RUN NOTES (verified vs assumed):
#   verified: 1,066 reorder pairs keyed "sentence_reorder_light:<id>" in gsm8k_extra_perturbed.jsonl; labels
#             1,006 Y / 38 N / 22 U by id in reorder_validity_full.csv; prompt, template call, SamplingParams,
#             scoring A/B copied from full_qwen3.py; 4,096 reference numbers come from qwen3_full.jsonl at
#             run time (not hard-coded); the selection, resume, scoring and table code ran here on synthetic data.
#   assumed:  time about 30-60 min: 2,132 generations, most end well before 16k tokens (median 930 in the
#             pilot), but the 16k max_model_len lowers concurrency; the first chunk line shows the real speed.
import json, re, sys, os, signal, time, csv
from math import comb
from pathlib import Path

QF, REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MODEL, CAP, CHUNK = "Qwen/Qwen3-8B", 16384, 100
INSTR = ("Solve the following math problem. Show your reasoning, then write "
         "the final numeric answer on a new line in the form `#### <answer>`.\n\n"
         "Problem: {q}\n\nSolution:")
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
FB = re.compile(r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\**\s*(-?\d[\d,]*\.?\d*)", re.I)
BOX = re.compile(r"\\boxed\{\s*\\?\$?\s*(-?\d[\d,]*\.?\d*)")
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except (ValueError, TypeError): return t.strip() or None
def score(text):
    if "</think>" not in text: return False, None, None
    after = text.split("</think>", 1)[1]
    m = HASH.findall(after); a = norm(m[-1]) if m else None
    if a is None:
        f = FB.search(after); a = norm(f.group(1)) if f else None
    b = a
    if b is None:
        bx = BOX.findall(after); b = norm(bx[-1]) if bx else None
    return True, a, b
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n))

# 1) pairs and labels
pairs = [r for r in (json.loads(l) for l in open(REPO / "data/additional_perturb/gsm8k_extra_perturbed.jsonl") if l.strip())
         if r["pert_type"] == "sentence_reorder_light" and not r.get("pert_fail")]
lab = {r["id"]: r["label"] for r in csv.DictReader(open(REPO / "data/reorder_validity_full.csv"))}
key = lambda r: f'{r["pert_type"]}:{r["id"]}'
done = set()
if OUT.exists():
    for l in open(OUT):
        try: done.add(json.loads(l)["key"])
        except Exception: pass
todo = [r for r in pairs if key(r) not in done]
print(f"{len(pairs)} reorder pairs; {len(done)} done; {len(todo)} to generate", flush=True)

# 2) generate
if todo:
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=CAP + 1024, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    wrap = lambda q: tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=q)}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True)
    sp = SamplingParams(temperature=0, max_tokens=CAP)
    nch = (len(todo) + CHUNK - 1) // CHUNK
    with open(OUT, "a") as fo:
        for ci in range(nch):
            batch = todo[ci * CHUNK:(ci + 1) * CHUNK]
            prompts = [wrap(x) for r in batch for x in (r["q"], r["q_pert"])]
            t0 = time.time(); outs = llm.generate(prompts, sp, use_tqdm=False); dt = time.time() - t0
            for i, r in enumerate(batch):
                rec = {"key": key(r), "pair_id": str(r["id"]), "model": MODEL, "perturbation_type": r["pert_type"],
                       "gold_answer": norm(r["label"]), "max_new_tokens": CAP}
                for side, o in (("original", outs[2 * i].outputs[0]), ("perturbed", outs[2 * i + 1].outputs[0])):
                    closed, a, b = score(o.text)
                    rec.update({f"{side}_generation": o.text, f"{side}_finish_reason": o.finish_reason,
                                f"{side}_n_tokens": len(o.token_ids), f"{side}_think_closed": closed,
                                f"{side}_answer": a, f"{side}_answer_B": b})
                fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"chunk {ci+1}/{nch}: {len(batch)} pairs, {dt/60:.1f} min", flush=True)

# 3) table: 4096 run vs 16384 run
def cell(rows, sfx):
    sc = [(r["original_answer" + sfx] == r["gold_answer"], r["perturbed_answer" + sfx] == r["gold_answer"]) for r in rows
          if r["original_answer" + sfx] is not None and r["perturbed_answer" + sfx] is not None]
    n = len(sc); SC = sum(o and p for o, p in sc); SW = sum((not o) and (not p) for o, p in sc)
    H = sum(o and not p for o, p in sc); R = sum(p and not o for o, p in sc)
    co = sum(r["original_finish_reason"] == "length" for r in rows); cp = sum(r["perturbed_finish_reason"] == "length" for r in rows)
    return (f"{len(rows):5} {100*n/max(1,len(rows)):5.1f} {n:5} {SC:4} {SW:4} {H:5} {R:4} {100*(R-H)/max(1,n):+6.1f} "
            f"{mcn(H,R):7.4f}   {co:3} / {cp:3}")
r4 = [r for r in (json.loads(l) for l in open(QF) if l.strip()) if r["perturbation_type"] == "sentence_reorder_light"]
r16 = [json.loads(l) for l in open(OUT) if l.strip()]
for name, sfx in (("reading B", "_B"), ("reading A", "")):
    print(f"\n=== sentence_reorder_light, {name} ===")
    print(f"{'condition':9} {'subset':6} {'pairs':>5} {'cov%':>5} {'n':>5} {'SC':>4} {'SW':>4} {'Hurt':>5} {'Rep':>4} {'net':>6} {'p':>7}   cap orig / pert")
    for sub in ("all", "Y", "N", "U"):
        for cond, rows in (("4096", r4), ("16384", r16)):
            rs = [r for r in rows if sub == "all" or lab.get(r["pair_id"]) == sub]
            print(f"{cond:9} {sub:6} {cell(rs, sfx)}")
sys.stdout.flush()
if todo: os.killpg(os.getpgrp(), signal.SIGKILL)
