# Beyond Answer Flips: Auditing Perturbation Robustness in Mathematical Reasoning

Code and data for the anonymous ARR submission. Every table and figure in the paper except the stochastic-decoding check (App. L, Table 19) can be recomputed from the released files without a GPU; the sampled outputs of App. L are not included and are available on request. What this reproduces is the path from scored model outputs to the paper's statistics; re-running the generation itself needs the pipeline scripts and a GPU. For the budget sweep and GSM-Plus, the raw generations are included, so extraction can also be checked end to end.

## Reproduce the tables

    python analysis/recompute_stats.py      # GSM8K Table 2 / App. A, SVAMP Tables 8-9 / App. C, GSM-Symbolic, 32B scale check, pooled shares, conditional rates
    python analysis/recompute_legacy.py     # legacy full-sample and marker-only comparison (App. B; main-run data)
    python analysis/gsmplus_stats.py        # GSM-Plus Table 4 (512 tokens) and App. E (200 tokens)
    python analysis/fig_proxy_failure.py    # Figure 1
    python analysis/fig_budget_sweep.py     # Figure 2 (budget sweep, from data/budget_regen)
    python analysis/sw_analysis.py          # App. J: Stable-Wrong problem features and first-error relation
    python analysis/newly_readable.py       # App. M: why problems become readable from 200 to 512 tokens (writes a reading sample)
    python analysis/missing_bounds.py       # App. M: full-sample bounds over unreadable outputs (Table 20; GSM8K, reorder Y, GSM-Symbolic, GSM-Plus)
    python pilot/rescore_pilot.py pilot/pilot_mistral.jsonl   # Limitations: Mistral raw vs chat-template check (100 questions), both formats rescored with one rule
    # pilot/chat_template_pilot.py generates pilot/pilot_mistral.jsonl (GPU; run with setsid)
    python pilot/score_template_run.py <folder with full_<model>.jsonl> pilot/template_pairs.jsonl   # App. chat-template rerun: raw vs chat, three rules
    # pilot/template_matched_run.py generates full_<model>.jsonl (GPU; 84,636 generations); the three output files are in data/template_rerun/
    python pilot/score_harness.py 256=<out256 folder> 1024=<out1024 folder>   # App. LM Evaluation Harness check (Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28, lm_eval v0.4.13)
    # pilot/harness_check_colab.py runs lm_eval 0.4.13 at 256 and 1024 tokens (GPU)
    python pilot/build_harness_pert_tasks.py pilot/template_pairs.jsonl   # builds one Harness task per perturbation (same few-shot examples by position)
    python pilot/score_harness_pairs.py 256=<out256>,1024=<out1024> 256=<pert256>,1024=<pert1024> <keep.json>   # App. paired Harness check
    # pilot/harness_pairs_colab.py runs the perturbation tasks at 256 and 1024 tokens (GPU)
    # the Harness outputs (out256, out1024, pert256, pert1024, keep.json) are in data/harness_check/
    python qwen3/score_qwen3.py data/qwen3/qwen3_full_scored.jsonl .        # App. H: Qwen3 table (readings A and B), cap hits, identity pairs
    python qwen3/check_qwen3_reorder.py data/qwen3/qwen3_full_scored.jsonl . # App. H: reordering by validity label, budget-exhausted pairs
    python qwen3/noise_floor_qwen3.py data/qwen3/qwen3_full_scored.jsonl data/qwen3/qwen3_noise_scored.jsonl .   # App. H: cross-run answer-change rate (summary only; no GPU when the output file exists)
    python qwen3/reorder16k_qwen3.py data/qwen3/qwen3_full_scored.jsonl . data/qwen3/qwen3_reorder16k_scored.jsonl # App. H: reordering at 16,384 tokens next to 4,096 (summary only)
    python qwen3/trace_reorder_runs.py      # App. H: each reordering pair's state traced from the 4,096-token run to the 16,384-token run

`recompute_stats.py` and `recompute_legacy.py` read `data/scored_export.csv`, one row per (dataset, model, perturbation, pair) with the extracted answer, gold, marker flag, scorable flag and finish_reason for both sides. `gsmplus_stats.py` reads the raw GSM-Plus generations in `data/gsmplus/`.

## Pipeline

- `pipeline/perturbations.py`: the five perturbation functions (name_swap, number_paraphrase, irrelevant_context, question_prefix, sentence_reorder_light). The pair files they produced are in `data/pairs/` (GSM8K and SVAMP, first two perturbations) and `data/additional_perturb/` (the other three).
- `pipeline/regenerate_vllm.py`: generation for GSM8K, SVAMP, GSM-Symbolic and the budget sweep (vLLM, greedy, float16, raw completion prompt, `finish_reason` recorded). The prompt is in the paper's Appendix F.
- `pipeline/gen_gsmplus.py`: generation for the two gold-preserving GSM-Plus variant types.
- `analysis/unified_extraction.py`: the three-step extractor (marker; explicit final-answer statement; otherwise unscorable).
- `analysis/export_scored.py`: builds `data/scored_export.csv` from the raw generation files.

## Data

- `data/scored_export.csv`: per-pair scoring for all GSM8K, SVAMP, GSM-Symbolic and 32B cells.
- `data/budget_regen/`: raw generations of the budget sweep (3 models x 5 budgets, 1,319 GSM8K problems with the name_swap / number_paraphrase pairs).
- `data/gsmplus/`: raw generations for GSM-Plus (3 models x 2 budgets, 2,638 pairs each).
- `data/reorder_validity_full.csv`: manual labels (preserved / not preserved / uncertain) with reasons for all 1,066 sentence_reorder_light pairs.
- `data/validity_audit_sample_judged.csv`: the 100-pair-per-perturbation manual validity audit.
- `data/fallback_audit_sample_judged.csv`, `data/fallback_audit_marker_text_judged.csv`: manual audits of the explicit-answer fallback (120 + 83 outputs).
- `data/gsmplus_distractor_sample.jsonl`, `data/gsmplus_distractor_check.json`: the 40-pair manual check of GSM-Plus distractor variants.
- `data/sw_error_labels.csv`: manual first-error labels with one-line justifications for all 241 eligible Stable-Wrong pairs of the 512-token sweep (App. J).
- `data/gsm8k_test.jsonl`: the GSM8K test set (OpenAI, MIT license), used for the gold-solution step counts in App. J.
- `data/template_rerun/`: raw-prompt and chat-template generations of all 7,053 GSM8K pairs for the three main models (App. chat-template rerun; input to `pilot/score_template_run.py`).
- `data/harness_check/`: LM Evaluation Harness v0.4.13 outputs for Qwen2.5-7B-Instruct at 256 and 1,024 tokens: original questions (`out256`, `out1024`), the perturbation tasks (`pert256`, `pert1024`), the pair positions (`keep.json`), and the full texts of the extraction disagreements (input to `pilot/score_harness.py` and `pilot/score_harness_pairs.py`).

The raw main-run generation files (`data/clean_regen/`, `data/svamp_regen/`, `data/model_size_scan/`) are not included because of size; `scored_export.csv` is their complete scored export and is sufficient for every number of the main experiments. They are available on request.

## Data licenses

- GSM8K: MIT license (OpenAI). GSM8K questions appear in `data/gsm8k_test.jsonl` and, with our perturbations, in `data/pairs/`, `data/additional_perturb/` and the generation files.
- SVAMP: MIT license. SVAMP questions, with our perturbations, appear in `data/pairs/svamp_perturbed_valid.jsonl` and `data/additional_perturb/svamp_extra_perturbed.jsonl`.
- GSM-Plus: CC BY-SA 4.0 (Li et al., 2024; Hugging Face `qintongli/GSM-Plus`). `data/gsmplus/` and `data/gsmplus_distractor_sample.jsonl` contain GSM-Plus questions unchanged, with our model outputs and labels added; these files are shared under CC BY-SA 4.0.
- GSM-Symbolic: CC BY-NC-ND 4.0. No GSM-Symbolic questions are released; the repository contains only model outputs and scores for it.
- Model outputs, manual labels and code: released for research use.

## Reasoning-model check (Qwen3-8B, thinking mode; App. H)

Run under its own configuration: the Appendix F instruction wrapped in Qwen3's chat template with thinking enabled, greedy decoding, 4,096 tokens, bfloat16, vLLM 0.31.0, one A100 40 GB. Answers are read only from the text after the closing think tag, under reading A (the unified extractor) and reading B (A plus `\boxed{N}` as a last step).

- `qwen3/pilot_qwen3.py`: 120-generation pilot (timing, length, cap hits, readability).
- `qwen3/full_qwen3.py`: generation for all 7,053 GSM8K pairs (5,734 perturbation pairs and 1,319 identity pairs; 14,106 generations).
- `qwen3/score_qwen3.py`: the four-state table under readings A and B, next to the three main models; cap hits by type and side; identity pairs.
- `qwen3/check_qwen3_reorder.py`: sentence_reorder_light split by the validity labels; pairs where one side is correct and the other reaches the budget.
- `qwen3/noise_floor_qwen3.py`: regenerates the 1,319 original questions in a second run with shuffled order and compares final answers with the first run (cross-run answer-change rate).
- `qwen3/reorder16k_qwen3.py`: regenerates both sides of all 1,066 reordering pairs at 16,384 tokens in one run, next to the 4,096-token cell.
- `qwen3/trace_reorder_runs.py`: traces each reordering pair's state from the 4,096-token run to the 16,384-token run.
- `qwen3/fraction_check.py`: counts final answers written as fractions and checks whether reading them correctly changes any correctness label (needs the full generation file).
- `qwen3/strip_generations.py`: removes the generation text from an output file.

The generation scripts start vLLM and stop its worker processes at the end by killing their own process group, so run them as `setsid python qwen3/<script>.py ...`.

`data/qwen3/` holds the outputs with the generation text removed (answers, gold, finish reasons, token counts); the scoring scripts above run on them without a GPU. The full generation files, including the thinking traces, are available on request because of size; `fraction_check.py` and the worked example in App. H need them, every other number in App. H is reproduced from `data/qwen3/`.

## Environment

Python 3.10+. The recompute and statistics scripts use only the standard library; `fig_proxy_failure.py` and `fig_budget_sweep.py` need matplotlib (and `fig_proxy_failure.py` numpy). Generation used vLLM (0.22.1 for GSM-Plus; 0.31.0 for Qwen3, the chat-template rerun, and the Harness checks) with `datasets` for GSM-Plus; the Harness checks used lm_eval 0.4.13. `pilot/score_harness.py` and `pilot/score_harness_pairs.py` also need `transformers` (tokenizer only).
