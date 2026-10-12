# WHY: Add a newer reasoning model (Qwen3-8B, thinking mode) to the GSM8K main grid with the SAME pairs,
#      prompt text, greedy decoding, and pair design as the paper, so its four-state counts can be compared
#      to the three 2024-era models. The pilot showed the run is feasible (cap hits 2/120) but that Qwen3
#      often ends with \boxed{N} instead of the requested #### line (16/120), so every generation is saved
#      and scored two ways from the same text, with no rerun needed for either scoring.
# PROCESS: 1) load the same 7,053 GSM8K pairs as the main run: data/pairs/gsm8k_perturbed.jsonl
#             (none, name_swap, number_paraphrase) + data/additional_perturb/gsm8k_extra_perturbed.jsonl
#             (irrelevant_context, question_prefix, sentence_reorder_light), skipping pert_fail rows;
#          2) for each pair build TWO prompts, original and perturbed, exactly like pipeline/regenerate_vllm.py
#             (the "none" pairs have identical sides and act as the identity control, so the original is NOT
#             shared across pairs; that would make the control zero by construction);
#          3) wrap the Appendix F instruction in Qwen3's chat template with enable_thinking=True;
#          4) generate greedily, max_tokens=4096, in chunks of 500 pairs (1,000 prompts); write each chunk to
#             the output file at once, and skip pair_ids already in the file, so a Colab disconnect only
#             loses the current chunk;
#          5) per side: drop everything before </think> (no </think> = unscorable), then
#             scoring A = the paper's unified rule (last #### number, else "answer is N", else unscorable);
#             scoring B = scoring A, plus \boxed{N} as a last step before unscorable;
#          6) stop vLLM at the end.
# RESULT: one JSON line per pair in OUT (same field names as the main-run files, plus *_answer_B), and log
#         lines like
#           7053 pairs loaded; 0 done; 7053 to generate
#           chunk 1/15: 500 pairs, 1000 gens, 6.1 min, cap 1.4%, unscorable A 13.2% B 1.6%
#           ...
#           Done: 7053 pairs. cap 1.6%  no </think> 1.6%  unscorable A 14.0%  B 2.0%
#         Time upper bound from the pilot: 14,106 generations x 0.58 s = 2.3 h; larger batches usually run
#         faster than the pilot's 120.
#
# DRY-RUN NOTES (verified vs assumed):
#   verified: pair counts (none 1,319; irrelevant_context 1,319; question_prefix 1,319; name_swap 1,067;
#             sentence_reorder_light 1,066; number_paraphrase 963 = 7,053, equal to the per-model count in
#             data/scored_export.csv); field names id, q, q_pert, label, pert_fail, pert_type; the main run
#             generates both sides per pair (pipeline/regenerate_vllm.py); HASH and FB regexes and the
#             "last #### number" rule copied from analysis/unified_extraction.py; chat template call,
#             bfloat16 load and 4096 cap ran in the pilot; 16/16 boxed pilot answers match \boxed{N}.
#   assumed:  the Colab GPU stays connected for about 2 h (resume handles a disconnect).
#   differences from the main run, to disclose in the appendix: chat template with thinking mode instead
#             of the raw completion prompt; bfloat16 instead of float16; 4,096 tokens instead of 512.
#   artifact checks after the run: (a) if the Hurt/Repair counts under A and B differ a lot, the format rule
#             drives the result; (b) a cap hit on an original side removes that pair, so cap hits are
#             reported per perturbation type; (c) the "none" control should show near-zero flips; if not,
#             batch nondeterminism is large and must be reported as the noise floor.
import json, re, sys, os, signal, time
from pathlib import Path

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODEL, CAP, CHUNK = "Qwen/Qwen3-8B", 4096, 500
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
    """Returns (closed, answer_A, answer_B)."""
    if "</think>" not in text: return False, None, None
    after = text.split("</think>", 1)[1]
    m = HASH.findall(after)
    a = norm(m[-1]) if m else None
    if a is None:
        f = FB.search(after); a = norm(f.group(1)) if f else None
    b = a
    if b is None:
        bx = BOX.findall(after); b = norm(bx[-1]) if bx else None
    return True, a, b

# 1) pairs, same filter as the main run
pairs = []
for f in ["data/pairs/gsm8k_perturbed.jsonl", "data/additional_perturb/gsm8k_extra_perturbed.jsonl"]:
    pairs += [r for r in (json.loads(l) for l in open(REPO / f) if l.strip()) if not r.get("pert_fail")]
done = set()
if OUT.exists():
    for l in open(OUT):
        try: done.add(json.loads(l)["key"])
        except Exception: pass
key = lambda r: f'{r["pert_type"]}:{r["id"]}'      # ids repeat across the two pair files
todo = [r for r in pairs if key(r) not in done]
print(f"{len(pairs)} pairs loaded; {len(done)} done; {len(todo)} to generate", flush=True)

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
            cap = ua = ub = 0
            for i, r in enumerate(batch):
                rec = {"key": key(r), "pair_id": str(r["id"]), "model": MODEL, "perturbation_type": r["pert_type"],
                       "gold_answer": norm(r["label"]), "max_new_tokens": CAP}
                for side, o in (("original", outs[2 * i].outputs[0]), ("perturbed", outs[2 * i + 1].outputs[0])):
                    closed, a, b = score(o.text)
                    rec.update({f"{side}_generation": o.text, f"{side}_finish_reason": o.finish_reason,
                                f"{side}_n_tokens": len(o.token_ids), f"{side}_think_closed": closed,
                                f"{side}_answer": a, f"{side}_answer_B": b})
                    cap += o.finish_reason == "length"; ua += a is None; ub += b is None
                fo.write(json.dumps(rec) + "\n")
            fo.flush()
            n = 2 * len(batch)
            print(f"chunk {ci+1}/{nch}: {len(batch)} pairs, {n} gens, {dt/60:.1f} min, cap {100*cap/n:.1f}%, "
                  f"unscorable A {100*ua/n:.1f}% B {100*ub/n:.1f}%", flush=True)

# overall summary over the whole file (also covers resumed runs)
rows = [json.loads(l) for l in open(OUT)]
sides = [(r[f"{s}_finish_reason"], r[f"{s}_think_closed"], r[f"{s}_answer"], r[f"{s}_answer_B"])
         for r in rows for s in ("original", "perturbed")]
n = len(sides)
print(f"Done: {len(rows)} pairs. cap {100*sum(x[0]=='length' for x in sides)/n:.1f}%  "
      f"no </think> {100*sum(not x[1] for x in sides)/n:.1f}%  "
      f"unscorable A {100*sum(x[2] is None for x in sides)/n:.1f}%  B {100*sum(x[3] is None for x in sides)/n:.1f}%")
sys.stdout.flush()
if todo: os.killpg(os.getpgrp(), signal.SIGKILL)   # stop vLLM only if this run started it
