# ===================== CELL 1: install =====================
# WHY: run the LM Evaluation Harness at a fixed version, on the same vLLM version as the paper's rerun.
# PROCESS: install lm_eval 0.4.13 with its vLLM extra, pinned to vLLM 0.31.0; mount Drive so outputs survive.
# RESULT: installs without error. If Colab asks to restart the runtime, restart once, then run CELL 2.
# DRY-RUN NOTES: verified: lm_eval 0.4.13 is the current PyPI release; it requires vllm>=0.18.
#                assumed (not testable here, no GPU): lm_eval 0.4.13 runs with vLLM 0.31.0.
!pip install -q "lm_eval[vllm]==0.4.13" "vllm==0.31.0"
from google.colab import drive
drive.mount("/content/drive")

# ===================== CELL 2: generate at 256 and 1024 tokens =====================
# WHY: get Harness GSM8K outputs for Qwen2.5-7B-Instruct at the Harness default budget (256) and at 1024, so the
#      same generations can be scored by the Harness filters and by the paper's extractor.
# PROCESS: for each budget, run lm_eval as a subprocess with the NATIVE gsm8k task (5-shot, prompt
#          "Question: ...\nAnswer:", stop at "Question:", "</s>", "<|im_end|>", greedy), no chat template (Harness
#          default), default seeds (so the default 5-shot examples), float16 like the paper; --log_samples saves
#          every response. Each budget writes to its own new folder (the cell stops if the folder exists).
#          The installed versions are printed first. The subprocess runs in its own session and its whole process group is killed at the
#          end, so no vLLM worker keeps the GPU.
# RESULT: two Harness result tables (one per budget) and two folders on Drive with samples_gsm8k_*.jsonl.
# DRY-RUN NOTES: verified in lm_eval 0.4.13 source: gsm8k.yaml contents; vLLM backend default max_gen_toks=256
#          and its constructor accepts max_gen_toks; --log_samples writes samples_<task>_<date>.jsonl.
#          assumed: about 5 minutes per budget on an A100 (mostly model loading; the rerun generated
#          2,000 Qwen outputs per 1.2 min).
import os, subprocess, signal
from importlib.metadata import version
from google.colab import userdata
print("installed: lm_eval", version("lm_eval"), " vllm", version("vllm"), " transformers", version("transformers"))
env = dict(os.environ, HF_TOKEN=userdata.get("HF_TOKEN"))
BASE = "/content/drive/MyDrive/harness_check"
for budget in (256, 1024):
    out = f"{BASE}/out{budget}"
    if os.path.exists(out):                      # one run per folder, so the scorer cannot read a stale run
        raise SystemExit(f"{out} already exists: rename or delete it, then rerun this cell")
    cmd = ["lm_eval", "--model", "vllm",
           "--model_args", f"pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=float16,max_model_len=4096,"
                           f"gpu_memory_utilization=0.85,max_gen_toks={budget}",
           "--tasks", "gsm8k", "--batch_size", "auto", "--log_samples", "--output_path", out]
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        p.wait()
    finally:
        try: os.killpg(p.pid, signal.SIGKILL)      # stop any vLLM worker left in this run's process group
        except ProcessLookupError: pass
    print(f"budget {budget}: exit code {p.returncode}")

# ===================== CELL 3: score =====================
# WHY: compare Harness strict-match, Harness flexible-extract, and the paper's unified extractor on the same
#      generations, at both budgets.
# PROCESS: upload score_harness.py to /content first; it reads both folders (see its header).
# RESULT: see the expected output below; paste the whole output back.
!python /content/score_harness.py 256=/content/drive/MyDrive/harness_check/out256 1024=/content/drive/MyDrive/harness_check/out1024

# ===================== EXPECTED OUTPUT (format; the numbers are what we are measuring) =====================
# CELL 2, once per budget: a Harness table like
#   |Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
#   |gsm8k|      3|flexible-extract|     5|exact_match|↑  |0.xxxx|±  |0.0xxx|
#   |     |       |strict-match    |     5|exact_match|↑  |0.xxxx|±  |0.0xxx|
#   budget 256: exit code 0
#   (first line of CELL 2) installed: lm_eval 0.4.13  vllm 0.31.0  transformers <version>
# CELL 3:
#   ===== budget 256: lm_eval 0.4.13  git None  transformers <version>
#     model_args: pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=float16,max_model_len=4096,gpu_memory_utilization=0.85,max_gen_toks=256
#     task generation_kwargs: {'until': ['Question:', '</s>', '<|im_end|>'], 'do_sample': False, 'temperature': 0.0}  CLI gen_kwargs: ...
#     effective token limit: 256  num_fewshot: 5  fewshot_seed: 1234
#     file samples_gsm8k_<date>.jsonl: 1319 distinct questions, both filters present
#     truncation (ESTIMATE from token count): <n> (<x>%)   mean tokens <m>   max tokens <= 256
#     rule                readable  Harness acc  our numeric acc
#     strict-match           xx.x%        xx.x%            xx.x%
#     flexible-extract       xx.x%        xx.x%            xx.x%
#     unified                xx.x%            -            xx.x%
#     strict-match: Harness string match and our numeric match disagree on <n> questions   (then up to 10 examples)
#     flexible-extract: Harness string match and our numeric match disagree on <n> questions
#     flexible vs unified read different numbers: <k>  (flexible correct <a>, unified correct <b>)
#     readable only by unified <u>; only by flexible <f>
#       q<i> gold .. flexible .. unified .. ntok .. | '<end of the response>'   (up to 40 lines)
#   ===== budget 1024: ... (same lines)
#   check: same 1319 doc_ids, questions and prompts at both budgets
#   shared readable (unified, both budgets): <n>  accuracy 256: ..%  1024: ..%  change +x.x
#   Harness strict-match native accuracy change 256 -> 1024: +x.x points
#   Harness flexible-extract native accuracy change 256 -> 1024: +x.x points
# If any line starts with "STOP:", the run did not pass a check (wrong file count, duplicate or missing questions,
# limit not equal to the budget, different prompts between budgets): send me that line.
# "Harness acc" and "our numeric acc" may differ only on the listed questions (e.g. "18.00" vs gold "18");
# the Harness number is the native score, ours is reported next to it.
