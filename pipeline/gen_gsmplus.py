# WHY: Generate the GSM-Plus runs of the paper (Sec. 6.3, Appendix E): the two gold-preserving variant
#      types (problem understanding, distraction insertion), with the same prompt and decoding as every
#      other experiment, at a chosen token budget.
# PROCESS: 1) load GSM-Plus test split, keep the two variant types, assert variant gold == seed gold;
#          2) generate the seed question once and every variant with vLLM (greedy, float16, raw prompt,
#             no chat template); 3) write one jsonl row per (seed, variant) pair with both generations
#             and finish_reason. Score with analysis/gsmplus_stats.py.
# RESULT: data/gsmplus/regen_<model>_gsmplus_b<budget>.jsonl, 2,638 rows; prints row count and
#         finish_reason tallies. Usage: python pipeline/gen_gsmplus.py <hf_model_id> <max_new_tokens>
#         e.g. python pipeline/gen_gsmplus.py Qwen/Qwen2.5-7B-Instruct 512
import json, os, sys, collections
from pathlib import Path
from datasets import load_dataset
from vllm import LLM, SamplingParams

model_id, budget = sys.argv[1], int(sys.argv[2])
PROMPT = ("Solve the following math problem. Show your reasoning, then write "
          "the final numeric answer on a new line in the form `#### <answer>`.\n\n"
          "Problem: {q}\n\nSolution:")
KEEP = {"problem understanding", "distraction insertion"}
OUT = Path(__file__).resolve().parents[1] / "data" / "gsmplus"
OUT.mkdir(parents=True, exist_ok=True)
tag = model_id.split("/")[-1]
path = OUT / f"regen_{tag}_gsmplus_b{budget}.jsonl"
if path.exists() and path.stat().st_size > 0:
    print("exists, skip:", path); sys.exit(0)

ds = load_dataset("qintongli/GSM-Plus", split="test")
rows = [r for r in ds if r["perturbation_type"] in KEEP]
bad = [r for r in rows if str(r["answer"]).strip() != str(r["seed_answer"]).strip()]
print(f"kept {len(rows)} variants (expected 2638); gold differs from seed gold in {len(bad)} (expected 0)")
assert len(rows) == 2638 and len(bad) == 0

llm = LLM(model=model_id, dtype="float16", max_model_len=2048, gpu_memory_utilization=0.9)
sp = SamplingParams(temperature=0, max_tokens=budget)
seeds = sorted({r["seed_question"] for r in rows})
seed_out = {q: o.outputs[0] for q, o in zip(seeds, llm.generate([PROMPT.format(q=q) for q in seeds], sp))}
pert_out = llm.generate([PROMPT.format(q=r["question"]) for r in rows], sp)
fr = collections.Counter()
with open(path, "w") as f:
    for i, (r, po) in enumerate(zip(rows, pert_out)):
        so = seed_out[r["seed_question"]]; po = po.outputs[0]
        fr["orig_" + so.finish_reason] += 1; fr["pert_" + po.finish_reason] += 1
        f.write(json.dumps({
            "pair_id": f"gsmplus_{i}", "model": model_id, "max_new_tokens": budget,
            "perturbation_type": r["perturbation_type"].replace(" ", "_"),
            "gold_answer": str(r["seed_answer"]).strip(),
            "original_question": r["seed_question"], "perturbed_question": r["question"],
            "original_generation": so.text, "original_finish_reason": so.finish_reason,
            "perturbed_generation": po.text, "perturbed_finish_reason": po.finish_reason,
        }) + "\n")
print(path, "rows:", len(rows), dict(fr))
# Note: some vLLM versions leave the engine subprocess alive after the script returns. If a batch
# driver hangs here, run each invocation with `setsid` and redirect output, or add
# `import signal; os.killpg(os.getpgrp(), signal.SIGKILL)` as the last line when running under setsid.
