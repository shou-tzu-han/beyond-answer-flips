# WHY: The extended-budget rerun showed that greedy decoding on this stack gives different text across runs
#      (all 145 regenerations diverged, median at about 600 characters). The Qwen3 identity control (0 answer
#      changes in 1,236 pairs) therefore only shows WITHIN-run stability. This script measures the CROSS-run
#      noise floor: regenerate every original GSM8K question once more under the same 4,096-token setting in
#      a fresh run with shuffled order, and count how many final answers differ from the first run.
#      The Hurt and Repair rates of the four meaning-preserving edits (0.1-0.6%) must be read against this.
# PROCESS: 1) take the 1,319 identity pairs ("none") from qwen3_full.jsonl: their original_generation and
#             original_answer_B are the first-run reference;
#          2) shuffle the 1,319 questions with a fixed seed (so the batch composition differs from run 1,
#             where they were processed in file order) and regenerate all of them in ONE batch with the
#             identical prompt, chat template, greedy decoding, 4,096 tokens, max_model_len 5,120;
#          3) score with readings A and B, compare with run 1 per question: same answer / different answer /
#             scorable in one run only / unscorable in both; also the divergence point of the text;
#          4) save one line per question; print the counts; stop vLLM.
# RESULT: OUT file and a summary like
#           1319 questions; generation took X min
#           text identical to run 1: k / 1319;  divergence point (chars) median ...
#           reading B: scorable in both ...  same answer ...  DIFFERENT answer n (x.x%)  one run only ...  neither ...
#             among different: run1 correct/run2 wrong a, run1 wrong/run2 correct b, both wrong c
#           reading A: (same line)
#         How to read: "DIFFERENT answer" over "scorable in both" is the cross-run answer-change rate under
#         greedy decoding; a and b are the cross-run Hurt and Repair with NO perturbation. If x.x% is close to
#         the 0.2-0.6% change rates of the four edits, those cells are within the noise floor.
#
# DRY-RUN NOTES (verified vs assumed):
#   verified: identity pairs have perturbation_type "none" and q == q_pert (checked in the pair file);
#             prompt, template call, SamplingParams, scoring A/B and max_model_len copied from full_qwen3.py
#             (the 4,096 run); the selection, scoring and summary code ran here on a synthetic file.
#   assumed:  one batch of 1,319 prompts fits vLLM's scheduler (it queues internally; the first run used
#             batches of 1,000 without problems). Time: 1,319 generations at the first run's 0.36 s each is
#             about 8 min, plus 1-2 min model load.
import json, re, sys, os, signal, time, random, statistics
from pathlib import Path

QF, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODEL, CAP = "Qwen/Qwen3-8B", 4096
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
    if "</think>" not in text: return None, None
    after = text.split("</think>", 1)[1]
    m = HASH.findall(after); a = norm(m[-1]) if m else None
    if a is None:
        f = FB.search(after); a = norm(f.group(1)) if f else None
    b = a
    if b is None:
        bx = BOX.findall(after); b = norm(bx[-1]) if bx else None
    return a, b

# 1) reference from run 1
ref = [json.loads(l) for l in open(QF) if l.strip()]
ref = [r for r in ref if r["perturbation_type"] == "none"]
qs = {}
for r in (json.loads(l) for l in open(Path(sys.argv[3]) / "data/pairs/gsm8k_perturbed.jsonl") if l.strip()):
    if r["pert_type"] == "none": qs[str(r["id"])] = r["q"]
items = [(r["pair_id"], qs[r["pair_id"]], r) for r in ref]
random.Random(20261011).shuffle(items)
print(f"{len(items)} questions (identity pairs), shuffled", flush=True)

# 2) regenerate
generated = not OUT.exists()
if generated:
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=CAP + 1024, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=q)}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=True) for _, q, _ in items]
    t0 = time.time(); outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=CAP), use_tqdm=False)
    print(f"generation took {(time.time()-t0)/60:.1f} min", flush=True)
    with open(OUT, "w") as fo:
        for (pid, q, r), o in zip(items, outs):
            g = o.outputs[0]; a, b = score(g.text); old = r["original_generation"]
            k = 0
            while k < min(len(old), len(g.text)) and old[k] == g.text[k]: k += 1
            fo.write(json.dumps({"pair_id": pid, "gold_answer": r["gold_answer"], "finish_reason": g.finish_reason,
                                 "n_tokens": len(g.token_ids), "answer": a, "answer_B": b,
                                 "run1_answer": r["original_answer"], "run1_answer_B": r["original_answer_B"],
                                 "run1_finish_reason": r["original_finish_reason"],
                                 "identical_text": g.text == old, "divergence_char": k, "generation": g.text}) + "\n")

# 3-4) summary
rows = [json.loads(l) for l in open(OUT) if l.strip()]
print(f"\ntext identical to run 1: {sum(r['identical_text'] for r in rows)} / {len(rows)};  "
      f"divergence point (chars) median {statistics.median(r['divergence_char'] for r in rows):.0f}")
print(f"cap hits: run 1 {sum(r['run1_finish_reason']=='length' for r in rows)}, run 2 {sum(r['finish_reason']=='length' for r in rows)}")
for name, k1, k2 in (("B", "run1_answer_B", "answer_B"), ("A", "run1_answer", "answer")):
    both = [r for r in rows if r[k1] is not None and r[k2] is not None]
    one = sum((r[k1] is None) != (r[k2] is None) for r in rows)
    neither = sum(r[k1] is None and r[k2] is None for r in rows)
    diff = [r for r in both if r[k1] != r[k2]]
    a = sum(r[k1] == r["gold_answer"] and r[k2] != r["gold_answer"] for r in diff)
    b = sum(r[k1] != r["gold_answer"] and r[k2] == r["gold_answer"] for r in diff)
    print(f"reading {name}: scorable in both {len(both)}  same answer {len(both)-len(diff)}  "
          f"DIFFERENT answer {len(diff)} ({100*len(diff)/max(1,len(both)):.1f}%)  one run only {one}  neither {neither}")
    print(f"  among different: run1 correct/run2 wrong {a}, run1 wrong/run2 correct {b}, both wrong {len(diff)-a-b}")
sys.stdout.flush()
if generated: os.killpg(os.getpgrp(), signal.SIGKILL)   # stop vLLM only if this run started it
