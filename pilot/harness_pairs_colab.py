# Run in the SAME Colab as before (lm_eval 0.4.13 and vLLM 0.31.0 already installed, Drive mounted).
# If the runtime was reset: run CELL 1 of harness_check_colab.py first (install + mount), then these cells.
# Upload to /content first: template_pairs.jsonl, build_harness_pert_tasks.py, score_harness_pairs.py

# ===================== CELL P1: build the perturbation tasks =====================
# WHY: put the paper's GSM8K pairs into the Harness so each perturbed question gets exactly the 5 few-shot examples
#      its original got in the native run (the Harness draws examples by question position from one seeded stream).
# PROCESS: build_harness_pert_tasks.py loads openai/gsm8k, maps each pair to its test position, writes one task per
#          perturbation type (plus "none", a second run of the originals) as a copy of the native gsm8k.yaml with
#          only the dataset changed; keep.json lists the positions that hold a real pair. keep.json is copied to Drive.
# RESULT (expected output):
#   none: 1319 pairs
#   name_swap: 1067 pairs
#   number_paraphrase: 963 pairs
#   irrelevant_context: 1319 pairs
#   question_prefix: 1319 pairs
#   sentence_reorder_light: 1066 pairs
#   train rows 7473  test rows 1319
# Any line starting with "STOP:" means a pair did not match a GSM8K test question, or its gold label differs from
# the GSM8K gold answer: send it to me.
!python /content/build_harness_pert_tasks.py /content/template_pairs.jsonl
!cp /content/pert_tasks/keep.json /content/drive/MyDrive/harness_check/keep.json

# ===================== CELL P2: generate at 256 and 1024 tokens =====================
# WHY: get the perturbed sides (and a second run of the originals) under the same native setup as out256/out1024.
# PROCESS: same command as CELL 2 of harness_check_colab.py, with --include_path to the new tasks and the six task
#          names; each budget writes to its own new folder (the cell stops if it exists); the whole process group
#          is killed at the end so no vLLM worker keeps the GPU.
# RESULT (expected output):
#   budget 256: exit code 0
#   budget 1024: exit code 0
# DRY-RUN NOTES: verified in lm_eval 0.4.13 source: --include_path loads YAML tasks from a folder; dataset_kwargs is
#          passed to datasets.load_dataset; the few-shot seed is set separately for every task (evaluator.py), so
#          each task restarts the same stream. Assumed: about 10 minutes per budget (7,914 generations; the native
#          run of 1,319 took about 4 minutes including model loading).
import os, subprocess, signal
from google.colab import userdata
env = dict(os.environ, HF_TOKEN=userdata.get("HF_TOKEN"))
BASE = "/content/drive/MyDrive/harness_check"
TASKS = ",".join(f"gsm8k_pert_{t}" for t in ["none", "name_swap", "number_paraphrase", "irrelevant_context",
                                              "question_prefix", "sentence_reorder_light"])
for budget in (256, 1024):
    out = f"{BASE}/pert{budget}"
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists: rename or delete it, then rerun this cell")
    cmd = ["lm_eval", "--model", "vllm",
           "--model_args", f"pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=float16,max_model_len=4096,"
                           f"gpu_memory_utilization=0.85,max_gen_toks={budget}",
           "--include_path", "/content/pert_tasks", "--tasks", TASKS,
           "--batch_size", "auto", "--log_samples", "--output_path", out]
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        p.wait()
    finally:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
    print(f"budget {budget}: exit code {p.returncode}")
    if p.returncode != 0:                        # stop here, so a failed run is never scored
        raise SystemExit(f"STOP: budget {budget} failed; send me the output above")

# ===================== CELL P3: score the pairs =====================
# WHY: compute the paired analysis in the Harness at both budgets, Harness-style and with the paper's rule.
# PROCESS: see the header of score_harness_pairs.py (checks first, then tables). Paths are written out in full
#          because Colab did not fill {variables} inside a ! command earlier in this project.
# RESULT (expected output, format):
#   ===== budget 256: checks passed (identity prompts equal the native run; few-shot parts equal for all pairs; no prompt cut)
#     identity control (second run, same prompts): output text differs <n>/1319; flexible answer differs <n>/1319 (<x>%)
#     --- Harness strict-match (all pairs)
#     cell                         N     n   flip  Hurt   Rep   W2W   Delta    pFDR
#     name_swap                 1067  1067   x.x%   ...
#     ... (5 cells), then "pooled changes ...", then the same for flexible-extract and for the paper rule
#   ===== budget 1024: ...
#   ===== 256 vs 1024 tokens: flip / Delta per cell   (one line per view and cell)
# If any line starts with "STOP:", send me that line.
!python /content/score_harness_pairs.py 256=/content/drive/MyDrive/harness_check/out256,1024=/content/drive/MyDrive/harness_check/out1024 256=/content/drive/MyDrive/harness_check/pert256,1024=/content/drive/MyDrive/harness_check/pert1024 /content/drive/MyDrive/harness_check/keep.json
