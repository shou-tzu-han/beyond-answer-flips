# WHY: Before committing ~7,000 generations of a newer reasoning model (Qwen3-8B, thinking mode) to the
#      paper, measure on a small pilot whether it is feasible and measurable: time per generation, length
#      of the thinking text, how often the 4,096-token cap is hit, and how often the unified extractor can
#      read an answer. If the cap-hit or unreadable rate is high, the full run would reproduce exactly the
#      budget artifact the paper is about, and the result would not be comparable.
# PROCESS: 1) take the first 20 GSM8K problems that have all five perturbations available (fixed order,
#             no sampling, so the pilot is reproducible);
#          2) build 20 originals + up to 100 perturbed questions (name_swap, number_paraphrase,
#             irrelevant_context, question_prefix, sentence_reorder_light), skipping pert_fail rows;
#          3) wrap the SAME instruction text as Appendix F in Qwen3's chat template with
#             enable_thinking=True (the raw completion prompt would not trigger thinking mode);
#          4) generate greedily (temperature 0, as in the paper) with max_tokens=4096;
#          5) strip the <think>...</think> block, extract the answer from the remaining text with the
#             unified rule (#### number, else "answer is N", else unscorable), score against gold;
#          6) print timing, token statistics, cap-hit rate, unreadable rate, accuracy; save all outputs.
# RESULT: pilot_qwen3.jsonl (one row per generation) and a printed summary like
#           generations: 120  wall time: X s  (Y s per generation)
#           completion tokens: mean M, median D, max X
#           hit 4096 cap: k / 120   no </think>: k / 120   unreadable after strip: k / 120
#           accuracy (originals, readable): a / b
#         Decision rule: full run only if cap-hit <= 5% and unreadable <= 5%; full-run time is estimated
#         as (s per generation in this batch) x 7,053, which is pessimistic because larger batches run faster.
#
# DRY-RUN NOTES (verified vs assumed):
#   verified: pair files and field names (id, q, q_pert, label, pert_fail, pert_type) read from the repo;
#             counts 1,319 per type (1,066 for sentence_reorder_light); prompt text copied from Appendix F;
#             extractor regexes copied from analysis/unified_extraction.py.
#   assumed:  model id "Qwen/Qwen3-8B" on Hugging Face; Qwen3's chat template accepts enable_thinking;
#             the installed vLLM supports Qwen3. If any of these is wrong the script stops at load time,
#             before generating anything.
#   known risk: Qwen's model card advises against greedy decoding in thinking mode (possible endless
#             repetition). This pilot keeps greedy to match the paper and MEASURES the risk via the cap-hit rate.
import json, re, sys, os, signal, time, statistics, collections
from pathlib import Path
from vllm import LLM, SamplingParams

REPO = Path(sys.argv[1])            # path to the beyond-answer-flips folder
MODEL = "Qwen/Qwen3-8B"
CAP = 4096
N_SRC = 20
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
    except (ValueError, TypeError): return t.strip() or None
def extract(text):
    after = text.split("</think>", 1)[1] if "</think>" in text else None
    if after is None: return None, False
    m = HASH.findall(after)
    if m: return norm(m[-1]), True
    f = FB.search(after)
    return (norm(f.group(1)), True) if f else (None, True)

# 1-2) build the pilot set
rows = [json.loads(l) for l in open(REPO / "data/pairs/gsm8k_perturbed.jsonl") if l.strip()]
rows += [json.loads(l) for l in open(REPO / "data/additional_perturb/gsm8k_extra_perturbed.jsonl") if l.strip()]
by_q = collections.defaultdict(dict)
for r in rows:
    if r.get("pert_fail"): continue
    by_q[r["q"].strip()][r["pert_type"]] = r
TYPES = ["name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
src = [q for q in by_q if all(t in by_q[q] for t in TYPES)][:N_SRC]
items = []
for q in src:
    gold = norm(next(iter(by_q[q].values()))["label"])
    items.append(dict(kind="original", pert_type="none", question=q, gold=gold))
    for t in TYPES:
        items.append(dict(kind="perturbed", pert_type=t, question=by_q[q][t]["q_pert"], gold=gold))
print(f"pilot: {len(src)} source problems, {len(items)} generations")

# 3-4) generate
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=CAP + 1024, gpu_memory_utilization=0.9)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=it["question"])}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=True)
           for it in items]
t0 = time.time()
outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=CAP))
wall = time.time() - t0

# 5-6) score and summarize
ntok, cap, nothink, unread, acc = [], 0, 0, 0, [0, 0]
with open("pilot_qwen3.jsonl", "w") as f:
    for it, o in zip(items, outs):
        g = o.outputs[0]; n = len(g.token_ids); ntok.append(n)
        ans, closed = extract(g.text)
        cap += g.finish_reason == "length"; nothink += not closed; unread += ans is None
        if it["kind"] == "original" and ans is not None:
            acc[1] += 1; acc[0] += ans == it["gold"]
        f.write(json.dumps({**it, "generation": g.text, "finish_reason": g.finish_reason,
                            "n_tokens": n, "answer": ans}) + "\n")
N = len(items)
print(f"generations: {N}  wall time: {wall:.0f} s  ({wall/N:.2f} s per generation)")
print(f"completion tokens: mean {statistics.mean(ntok):.0f}, median {statistics.median(ntok):.0f}, max {max(ntok)}")
print(f"hit {CAP} cap: {cap} / {N}   no </think>: {nothink} / {N}   unreadable after strip: {unread} / {N}")
print(f"accuracy (originals, readable): {acc[0]} / {acc[1]}")
print(f"pessimistic full-run estimate: {wall/N*7053/3600:.1f} h for 7,053 generations")
# Stop the vLLM engine: some vLLM versions leave its worker process alive after the script ends, which
# keeps the GPU busy and hangs the Colab cell. Run this script under `setsid` so this kills only the
# script's own process group, never the Colab kernel. Flush first so the summary above is not lost.
sys.stdout.flush()
os.killpg(os.getpgrp(), signal.SIGKILL)
