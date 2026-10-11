# Beyond Answer Flips: Auditing Perturbation Robustness in Mathematical Reasoning

Code and data for the anonymous ARR submission. Every table and figure in the paper can be recomputed from the released files without a GPU. What this reproduces is the path from scored model outputs to the paper's statistics; re-running the generation itself needs the pipeline scripts and a GPU. For the budget sweep and GSM-Plus, the raw generations are included, so extraction can also be checked end to end.

## Reproduce the tables (no GPU)

    python analysis/recompute_stats.py      # GSM8K Table 2 / App. A, SVAMP Table 3 / App. C, GSM-Symbolic, 32B scale check, pooled shares, conditional rates
    python analysis/recompute_legacy.py     # legacy full-sample and marker-only comparison (App. B), Table 1 512-token rows
    python analysis/gsmplus_stats.py        # GSM-Plus Table 4 (512 tokens) and App. E (200 tokens)
    python analysis/fig_proxy_failure.py    # Figure 1
    python analysis/fig_budget_sweep.py     # Figure 2 (budget sweep, from data/budget_regen)
    python analysis/sw_analysis.py          # App. I: Stable-Wrong problem features and first-error relation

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
- `data/sw_error_labels.csv`: manual first-error labels with one-line justifications for all 241 eligible Stable-Wrong pairs of the 512-token sweep (App. I).
- `data/gsm8k_test.jsonl`: the GSM8K test set (OpenAI, MIT license), used for the gold-solution step counts in App. I.

The raw main-run generation files (`data/clean_regen/`, `data/svamp_regen/`, `data/model_size_scan/`) are not included because of size; `scored_export.csv` is their complete scored export and is sufficient for every number in the paper. They are available on request.

## Environment

Python 3.10+. The recompute and statistics scripts use only the standard library; `fig_proxy_failure.py` and `fig_budget_sweep.py` need matplotlib (and `fig_proxy_failure.py` numpy). Generation used vLLM (0.31.0 for GSM-Plus) with `datasets` for GSM-Plus.
