"""vLLM-based regen: drop-in replacement for regenerate.py.

Produces the same output schema plus per-side finish_reason and cap_hit, so the
budget audit can report ACTUAL truncation (finish_reason == "length"), not just
marker absence. Marker-less generations are recorded as unscorable (answer=None,
extract_fail=True); downstream analysis decides how to treat them.

Chunks pairs into groups (chunk_size pairs = 2*chunk_size prompts) and flushes
each chunk to disk so --resume works under walltime/session loss.
"""
import json, re, argparse, os
from pathlib import Path
from vllm import LLM, SamplingParams

PROMPT = ("Solve the following math problem. Show your reasoning, then write "
          "the final numeric answer on a new line in the form `#### <answer>`.\n\n"
          "Problem: {q}\n\nSolution:")
# Strict marker extraction (primary). Tolerates $ / * / whitespace after the marker.
ANS_RE = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")

def extract(text):
    m = ANS_RE.search(text)
    if not m: return None, True
    return m.group(1).replace(",", "").strip("."), False

def norm(a):
    if a is None: return None
    try:
        v = float(a); return str(int(v)) if v.is_integer() else str(v)
    except (ValueError, TypeError): return str(a).strip()

p = argparse.ArgumentParser()
p.add_argument("pairs")
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--max-new-tokens", type=int, default=512)
p.add_argument("--chunk-size", type=int, default=100,
               help="Pairs per chunk; results flushed to disk after each chunk")
p.add_argument("--limit", type=int, default=None)
p.add_argument("--resume", action="store_true")
p.add_argument("--gpu-mem-util", type=float, default=0.9)
p.add_argument("--quantization", default=None,
               help="Pass 'awq' or 'gptq' for pre-quantized models")
p.add_argument("--enforce-eager", action="store_true",
               help="Skip CUDA graph capture (saves memory on tight GPUs)")
p.add_argument("--max-model-len", type=int, default=4096,
               help="Max sequence length (lower frees KV-cache memory)")
args = p.parse_args()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)

# Load pairs
with open(args.pairs) as f:
    pairs = [json.loads(l) for l in f if l.strip()]
if args.limit: pairs = pairs[:args.limit]

# Resume: skip pair_ids already in output
done = set()
if args.resume and Path(args.out).exists():
    with open(args.out) as f:
        for line in f:
            try: done.add(json.loads(line)["pair_id"])
            except: pass
todo = [r for r in pairs if str(r["id"]) not in done]
print(f"{len(pairs)} pairs loaded; {len(done)} done; {len(todo)} to generate -> {args.out}")
if not todo:
    print("Nothing to do."); raise SystemExit(0)

# Load model once
llm_kwargs = dict(model=args.model, dtype="float16",
                  gpu_memory_utilization=args.gpu_mem_util,
                  max_model_len=args.max_model_len,
                  enforce_eager=args.enforce_eager, trust_remote_code=True)
if args.quantization: llm_kwargs["quantization"] = args.quantization
llm = LLM(**llm_kwargs)
sp = SamplingParams(temperature=0.0, top_p=1.0,
                    max_tokens=args.max_new_tokens, stop=None)
print(f"Loaded {args.model} (fp16, vLLM). max_tokens={args.max_new_tokens}")

def chunks(seq, n):
    for i in range(0, len(seq), n): yield seq[i:i+n]

with open(args.out, "a") as fo:
    for ci, batch in enumerate(chunks(todo, args.chunk_size)):
        prompts, meta = [], []
        for r in batch:
            prompts.append(PROMPT.format(q=r["q"]))
            meta.append((r["id"], r["pert_type"], r["label"], "original"))
            prompts.append(PROMPT.format(q=r["q_pert"]))
            meta.append((r["id"], r["pert_type"], r["label"], "perturbed"))
        outputs = llm.generate(prompts, sp)

        recs = {}
        for (pid, pt, gold, side), out in zip(meta, outputs):
            o = out.outputs[0]
            gen = o.text
            fr  = o.finish_reason                 # "stop" (EOS) or "length" (hit cap)
            ntok = len(o.token_ids)
            ans, fail = extract(gen); ans_n = norm(ans); gold_n = norm(gold)
            key = str(pid)
            if key not in recs:
                recs[key] = {"pair_id": key, "model": args.model,
                             "perturbation_type": pt, "gold_answer": gold_n,
                             "max_new_tokens": args.max_new_tokens,
                             "_fail_flags": [], "_cap": []}
            recs[key][f"{side}_generation"]    = gen
            recs[key][f"{side}_answer"]        = ans_n
            recs[key][f"{side}_finish_reason"] = fr
            recs[key][f"{side}_n_tokens"]      = ntok
            recs[key][f"{side}_marker"]        = not fail
            recs[key]["_fail_flags"].append(fail)
            recs[key]["_cap"].append(fr == "length")

        for key, r in recs.items():
            oa, pa = r.get("original_answer"), r.get("perturbed_answer")
            # Correctness only defined when an answer was extracted; None -> False,
            # but scorability is carried separately so analysis can exclude unscorable.
            r["original_correct"]  = (oa is not None) and (oa == r["gold_answer"])
            r["perturbed_correct"] = (pa is not None) and (pa == r["gold_answer"])
            r["scorable"]          = (oa is not None) and (pa is not None)
            r["flip"]              = (oa != pa)
            r["extract_fail"]      = any(r.pop("_fail_flags"))
            r["cap_hit"]           = any(r.pop("_cap"))
            fo.write(json.dumps(r) + "\n")
        fo.flush()
        print(f"chunk {ci+1}: wrote {len(recs)} pairs (cumulative {len(done) + (ci+1)*args.chunk_size})")

print(f"Done -> {args.out}")
