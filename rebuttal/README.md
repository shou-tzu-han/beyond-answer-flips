# Files added for the author response

Everything here was produced for the author response. Nothing in the original folders was changed.
Run the commands from the repository root, with these files in the folder `rebuttal/`.

## Model outputs (one JSON line per API call)

| File | Model | Data | Calls |
|---|---|---|---|
| `api_gpt-4.1-mini.jsonl` | gpt-4.1-mini | GSM8K pairs | 8,372 |
| `api_gpt-4.1.jsonl` | gpt-4.1 | GSM8K pairs | 8,372 |
| `api_meta-llama_llama-3.3-70b-instruct.jsonl` | Llama-3.3-70B-Instruct (one hosting provider) | GSM8K pairs | 8,372 |
| `csqa_gpt-4.1-mini.jsonl` | gpt-4.1-mini | CommonsenseQA validation | 4,884 |
| `csqa_gpt-4.1.jsonl` | gpt-4.1 | CommonsenseQA validation | 4,884 |

Each GSM8K file holds 1,319 original problems, 5,734 perturbed problems and 1,319 control repeats of the original.
Settings in every call: temperature 0, max 512 output tokens, seed 0, the prompt of `pipeline/regenerate_vllm.py`.
The API runs were made on 30 November and 1 December 2026. APIs are not fully deterministic.

## Labels

`mechanical_screen_labels.csv`: the 208 cases of the four mechanical perturbations that a rule-based screen marked
as doubtful. Each was read by hand and labeled Y (preserved), N (not preserved) or U (uncertain), with a reason.
40 name_swap pairs and 1 number_paraphrase pair are labeled N or U.

## How to recompute each number (no API call is needed)

All commands below only read files. `cd rebuttal` first.

| Result in the response | Command |
|---|---|
| Five GSM8K cells, shares and control for a new model | `python run_api_model.py score --pairs-dir .. --out api_gpt-4.1.jsonl` (same for the other two files) |
| Reordering on the 1,006 meaning-preserving pairs | `python reorder_valid.py api_gpt-4.1.jsonl ../data/reorder_validity_full.csv` |
| Same subset for the paper's models (must print -4.2 and -4.8) | `python reorder_valid.py selftest ../data/reorder_validity_full.csv ../data/scored_export.csv` |
| Rule check of all 4,668 mechanical pairs, and effects without the N and U pairs | `python mech_full_check.py .. mechanical_screen_labels.csv api_gpt-4.1-mini.jsonl api_gpt-4.1.jsonl api_meta-llama_llama-3.3-70b-instruct.jsonl` |
| CommonsenseQA table | `python nonmath_csqa.py score --model gpt-4.1` (downloads the public dataset; file must be `csqa_gpt-4.1.jsonl`) |
| SVAMP full-sample bounds | `python svamp_bounds.py ../data/scored_export.csv` |
| SVAMP under the legacy rule | `python svamp_legacy.py ../data/scored_export.csv` |
| Hurt / Repair / wrong-to-wrong shares per model | `python per_model_shares.py ../data/scored_export.csv` |
| How answers were read in an API file | `python audit_api.py api_gpt-4.1.jsonl` |

`python run_api_model.py selftest --export ../data/scored_export.csv` reproduces the paper's Qwen2.5-7B row
(reordering -6.0) with the same scoring code, as a check that the scoring matches the paper.

## How the outputs were generated

`python run_api_model.py run --model <name>` and `python nonmath_csqa.py run --model <name>`, with an API key in the
environment. For the 70B model the same script was pointed at an OpenAI-compatible hosting service, pinned to one provider.
