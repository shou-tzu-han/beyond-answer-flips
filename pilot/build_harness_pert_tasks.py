# WHY: Run the paper's GSM8K perturbation pairs inside LM Evaluation Harness v0.4.13 with the native gsm8k setup,
#      so the paired analysis (flip rate, Hurt, Repair, net change) can be computed in a widely used framework.
#      The Harness draws the 5 few-shot examples of each question from ONE random stream (seed 1234) in question
#      order (verified in 0.4.13 api/samplers.py and api/task.py), so the question at position j always gets the
#      same examples. To give each perturbed question exactly the examples its original got in the native run,
#      every perturbation becomes its own task whose question at position j is the variant of GSM8K test question j.
# PROCESS: 1) load openai/gsm8k (main) train and test with datasets, in their stored order;
#          2) write gsm8k_train.jsonl (few-shot pool, same rows and order as the native task);
#          3) map each pair's original question to its test index j (exact text match; stop if any is missing or
#             ambiguous) and check that the pair's gold label equals the GSM8K gold answer of question j (stop if not);
#          4) for each perturbation type (none, name_swap, number_paraphrase, irrelevant_context, question_prefix,
#             sentence_reorder_light) write <type>.jsonl with 1,319 rows: row j = {"question": perturbed text,
#             "answer": "#### gold"} if the pair exists, else the original question as a placeholder (scored never);
#             rows keep only "question" and "answer", like the native docs;
#          5) write one task YAML per type: a copy of the native gsm8k.yaml with only the dataset changed;
#          6) write keep.json: for each type, the positions j that hold a real pair.
# RESULT: /content/pert_tasks/ with 6 YAML files, 7 jsonl files and keep.json; printed counts per type
#         (none 1319, name_swap 1067, number_paraphrase 963, irrelevant_context 1319, question_prefix 1319,
#         sentence_reorder_light 1066). The "none" task reproduces the native prompts exactly; the scorer checks this.
import json, os, sys
from datasets import load_dataset
PAIRS, OUT = sys.argv[1], "/content/pert_tasks"
os.makedirs(OUT, exist_ok=True)
ds = load_dataset("openai/gsm8k", "main")
with open(f"{OUT}/gsm8k_train.jsonl", "w") as f:
    for r in ds["train"]: f.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")
test = [r["question"] for r in ds["test"]]
idx = {}
for j, q in enumerate(test): idx.setdefault(q.strip(), []).append(j)
TYPES = ["none", "name_swap", "number_paraphrase", "irrelevant_context", "question_prefix", "sentence_reorder_light"]
rows = {t: {} for t in TYPES}
for l in open(PAIRS):
    if not l.strip(): continue
    p = json.loads(l); js = idx.get(p["q"].strip(), [])
    if len(js) != 1: sys.exit(f"STOP: pair {p['key']} matches {len(js)} test questions")
    j = js[0]
    g = ds["test"][j]["answer"].split("####")[-1].strip().replace(",", "")
    if str(p["label"]).strip().replace(",", "") != g:
        sys.exit(f"STOP: pair {p['key']} label {p['label']} != GSM8K gold {g} for test question {j}")
    if j in rows[p["pert_type"]]: sys.exit(f"STOP: two pairs of type {p['pert_type']} for test question {j}")
    qp = test[j] if p["pert_type"] == "none" else p["q_pert"]   # identity rows: the exact native text
    rows[p["pert_type"]][j] = {"question": qp, "answer": f"#### {p['label']}"}
NATIVE = """output_type: generate_until
training_split: train
fewshot_split: train
test_split: test
doc_to_text: "Question: {{question}}\\nAnswer:"
doc_to_target: "{{answer}}"
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
    ignore_case: true
    ignore_punctuation: false
    regexes_to_ignore:
      - ","
      - "\\\\$"
      - "(?s).*#### "
      - "\\\\.$"
generation_kwargs:
  until:
    - "Question:"
    - "</s>"
    - "<|im_end|>"
  do_sample: false
  temperature: 0.0
repeats: 1
num_fewshot: 5
filter_list:
  - name: "strict-match"
    filter:
      - function: "regex"
        regex_pattern: "#### (\\\\-?[0-9\\\\.\\\\,]+)"
      - function: "take_first"
  - name: "flexible-extract"
    filter:
      - function: "regex"
        group_select: -1
        regex_pattern: "(-?[$0-9.,]{2,})|(-?[0-9]+)"
      - function: "take_first"
metadata:
  version: 3.0
"""
keep = {}
for t in TYPES:
    with open(f"{OUT}/{t}.jsonl", "w") as f:
        for j, q in enumerate(test):
            f.write(json.dumps(rows[t].get(j, {"question": q, "answer": ds["test"][j]["answer"]})) + "\n")
    keep[t] = sorted(rows[t])
    with open(f"{OUT}/gsm8k_pert_{t}.yaml", "w") as f:
        f.write(f"task: gsm8k_pert_{t}\ndataset_path: json\ndataset_kwargs:\n  data_files:\n"
                f"    train: {OUT}/gsm8k_train.jsonl\n    test: {OUT}/{t}.jsonl\n" + NATIVE)
    print(f"{t}: {len(keep[t])} pairs")
json.dump(keep, open(f"{OUT}/keep.json", "w"))
print("train rows", len(ds["train"]), " test rows", len(test))
