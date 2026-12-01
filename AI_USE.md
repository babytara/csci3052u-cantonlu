# Generative AI Use

## Tara Suleiman - Milestone 2, LD and Sentiment Analysis

**Tools used:** Claude 
**Date:** 2nd October 2026

| Purpose                                                                                                                            | Material Used                                                               | Verification                                                                  |
| ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| More help understanding Python concepts, including JSON Lines parsing, dictionary/list structures, `Counter`, and `setdefault` | Conceptual explanations only, all code was written by me                    | Ran each cell and reviewed the output to confirm the code worked as expected  |
| Reviewing plot style chosen by team                                                                                                | Ask for feedback on the readability of the colour palette                   | Reviewed the feedback and decided to keep the original colour palette         |
| Adjusting the histogram to zoom in on the most relevant data range                                                                 | Claude suggested using `plt.xlim()` to zoom in on the histogram’s x-axis | Ran the updated code and confirmed that the histogram displayed like I wanted |

**Verification statement:** All code in `notebooks/01_explore_ld_sentiment.ipynb` was written and executed by me. Every figure and statistic in the findings sections is reproduced by a cell in that notebook.

## Tara Suleiman, Milestone 3–4

- **Tool:** Claude (Anthropic), used as a coding and planning

### Model under evaluation (not an assistant)

- **Model:** Claude Haiku 4.5 (`claude-haiku-4-5-20251001`), Anthropic API, run on Oct 27, 2026. Zero-shot prompts are in `src/llm_eval.py`. Temperature was left at default.
- A first trial on Gemini 3.1 Flash-Lite was abandoned because of repeated 503 errors, and its results are not used.

## Olohigbe Uantioje - Milestone 3-4

**Tools used:** Claude 
Used for coding and explanation

### Comparison and Confusion Analysis

- Used to follow the structure of the LLM Evaluation prompt to give a similar format, as well as correct code for `compare.py` to grab `baseline_val.jsonl` and `llm_val.jsonl` properly
- Used to understand the different implications of having a 3-by-3 confusion matrix due to having more than two labels within each model.

## Tara Suleiman - Milestone 5–6

**Tools used:** Claude (Anthropic) 
**Date:** 1st December 2026

| Purpose                                                                       | Material Used                                                                                                                                                                                                                        | Verification                                                                                                       |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| Understand why `src/compare.py` failed (models not scored on the same rows) | Claude explained that baseline labels were integers and LLM labels were names, and suggested converting them with a label map. It also supplied corrected code for the bootstrap and plotting parts, which I merged into my version. | Ran `python -m src.compare` and checked the table matched the numbers from `src.paired_comparison`             |
| Fix the macro-F1 figure and add labels                                        | Claude suggested model display names, axis limits and a title.                                                                                                                                                                       | Opened `results/main_macro_f1.png` and checked it against the table                                              |
| Format and fix the new README, `reproduce.sh` and `.gitignore`            | Claude reviewed my draft, fixed typos and formatting, and noted that `reproduce.sh` was missing the `paired_comparison` command                                                                                                  | Followed the README from a fresh clone, ran `bash reproduce.sh`, and checked the output against the README table |

**Verification statement:** I ran every script and wrote every code. Claude was mainly used for code blocks and bugs.
