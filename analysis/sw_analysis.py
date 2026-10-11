# WHY: Appendix on Stable-Wrong pairs. Two questions: (1) do SW pairs differ from SC/Hurt/Repair pairs in
#      problem-level features (a difficulty proxy)? (2) when both answers are wrong, is the first reasoning
#      error the same on both sides? (manual labels, data/sw_error_labels.csv)
# PROCESS: (1) GSM8K main run (data/scored_export.csv, 512 tokens, unified extractor), name_swap and
#          number_paraphrase pooled, scorable pairs only; features from the original question and the official
#          gold solution (data/gsm8k_test.jsonl): <<calc>> step count, question words, numerals in the question.
#          (2) tabulate the manual labels: answer relation x first-error relation, with extraction and
#          gold-ambiguous pairs reported separately as evaluation artifacts.
# RESULT: Table SW-features (per model, per state: n, mean steps, words, numerals) and Table SW-errors
#          (per model: n, artifacts, same/same, diff/same, diff/diff, same/diff, uncertain).
import csv, json, re, collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
gold={}
for l in open(ROOT/"data/gsm8k_test.jsonl"):
    d=json.loads(l); q=d["question"].strip()
    gold[q]=dict(steps=len(re.findall(r"<<",d["answer"])), words=len(q.split()), nums=len(re.findall(r"\d[\d,]*\.?\d*",q)))
pairs={str(json.loads(l)["id"]):json.loads(l)["q"].strip() for l in open(ROOT/"data/pairs/gsm8k_perturbed.jsonl") if l.strip()}
MODELS=["Qwen2.5-7B-Instruct","Meta-Llama-3-8B-Instruct","Mistral-7B-Instruct-v0.2"]
R=[r for r in csv.DictReader(open(ROOT/"data/scored_export.csv")) if r["dataset"]=="GSM8K" and r["pert"] in ("name_swap","number_paraphrase") and r["model"] in MODELS]
for r in R:
    r.update(gold[pairs[r["pair_id"]]])
    for k in ["o_robust","p_robust"]: r[k]=r[k]=="1"
    r["oc"]=r["o_robust"] and r["o_ans"]==r["o_gold"] and r["o_ans"]!=""
    r["pc"]=r["p_robust"] and r["p_ans"]==r["p_gold"] and r["p_ans"]!=""
def state(r):
    if not (r["o_robust"] and r["p_robust"]): return None
    if r["oc"] and r["pc"]: return "SC"
    if r["oc"]: return "Hurt"
    if r["pc"]: return "Repair"
    return "SW-same" if r["o_ans"]==r["p_ans"] else "SW-diff"
print("== Problem features by state (GSM8K main run, 512 tokens, name_swap + number_paraphrase, scorable pairs)")
for m in MODELS:
    g=collections.defaultdict(list)
    for r in R:
        if r["model"]==m and state(r): g[state(r)].append(r)
    print(m)
    for s in ["SC","Hurt","Repair","SW-same","SW-diff"]:
        v=g[s]; n=len(v)
        print(f"  {s:8} n={n:5} steps={sum(x['steps'] for x in v)/n:.2f} words={sum(x['words'] for x in v)/n:.1f} nums={sum(x['nums'] for x in v)/n:.2f}")
print("\n== First-error relation (manual labels; 512-token budget sweep, all eligible Stable-Wrong pairs)")
L=list(csv.DictReader(open(ROOT/"data/sw_error_labels.csv")))
for m in ["Qwen","Llama","Mistral","ALL"]:
    rr=[r for r in L if m=="ALL" or r["model"]==m]
    art=collections.Counter(r["error_type"] for r in rr if r["error_type"] in ("extraction","gold-ambiguous"))
    rest=[r for r in rr if r["error_type"] not in ("extraction","gold-ambiguous")]
    c=collections.Counter((r["answer_relation"],r["error_relation"]) for r in rest)
    print(f"  {m:8} n={len(rr):3} extraction={art['extraction']} gold-ambiguous={art['gold-ambiguous']} | remaining={len(rest):3} same/same={c[('same','same')]} same/diff={c[('same','different')]} diff/same={c[('different','same')]} diff/diff={c[('different','different')]} uncertain={c[('different','uncertain')]+c[('same','uncertain')]}")
