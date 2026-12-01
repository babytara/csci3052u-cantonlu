# CantoNLU benchmark: majority class vs TF-IDF logistic regression vs Claude Haiku 4.5

CSCI 3052U Machine Learning I, Group 12. Benchmark data: CantoNLU (Min et al., 2025, arXiv:2510.20670).

## Project Summary

We evaluate three models on three CantoNLU tasks: language identification (Cantonese, Mandarin, corrupted), sentiment (smile, ok, cry) and natural language inference (entailment, not entailment). The models are a majority-class baseline, character TF-IDF with logistic regression (hyperparameters selected on validation data), and zero-shot prompted Claude Haiku 4.5. Each model is evaluated once on the held-out test set, with macro-F1 as the main metric and 95% bootstrap confidence intervals.

**Main finding:** Claude is much stronger on NLI (macro-F1 0.874 vs 0.707) but weaker than the TF-IDF baseline on language identification (0.479 vs 0.630). On sentiment the two are close: accuracy is tied (McNemar p = 0.90), while macro-F1 favors the baseline (0.723 vs 0.677).

## Environment Setup

Requires Python 3.13 (tested on 3.13.9). Tested on Windows 11 with Git Bash.

```bash
git clone https://github.com/babytara/csci3052u-cantonlu.git
cd csci3052u-cantonlu
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
# .venv\Scripts\activate        # Windows cmd / PowerShell
# source .venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

All versions are pinned in `requirements.txt`. Regenerating the main results needs only numpy, pandas, matplotlib, scikit-learn and statsmodels; the other packages (datasets, notebook, anthropic) are for loading the data, running notebooks and calling the LLM. No API key is needed. All LLM replies are cached in `results/llm_cache.jsonl`.

## Data Setup

Regenerating the main results doesn't need a dataset download. The saved test predictions are committed in `results/`.

To retrain the baselines or rerun the LLM, clone CantoNLU into `data/canto-nlu/` (git-ignored) at the commit we used:

```bash
git clone https://github.com/Aatlantise/canto-nlu.git data/canto-nlu
git -C data/canto-nlu checkout 2283874
```

Rerunning the LLM also needs `ANTHROPIC_API_KEY` set as an environment variable. Never commit it. See `data/README.md` for source, licence and attribution.

## Main Result Regeneration

With the environment from the previous section active, run this from the repository root:

```bash
bash reproduce.sh
```

This script runs `python -m src.compare` and `python -m src.paired_comparison` on the saved test predictions (`results/baseline_test_preds.jsonl`, `results/llm_test_preds.jsonl`). It does not retrain anything or need an API key. Runtime: about 50 seconds on a laptop (48 s measured, Windows 11, Git Bash).

## Expected Output

`reproduce.sh` prints a results table and creates these files in `results/`:

- `main_macro_f1.png`: macro-F1 bar chart with confidence interval error bars
- `comparison.csv`: accuracy and macro-F1 with 95% bootstrap CIs
- `confusion_matrix_{task}_{model}.png`: one per task for TF-IDF LR and Claude Haiku 4.5
- `uncertainty_test.csv` and `paired_comparison_test.csv`: per-model CIs and the paired LR vs Claude differences

Test-set results (accuracy / macro-F1):

| Task             | Majority class  | TF-IDF + LR     | Claude Haiku 4.5 |
| ---------------- | --------------- | --------------- | ---------------- |
| Language ID (LD) | 0.6608 / 0.2653 | 0.6941 / 0.6295 | 0.5378 / 0.4790  |
| Sentiment        | 0.3333 / 0.1667 | 0.7287 / 0.7226 | 0.7317 / 0.6773  |
| NLI              | 0.5000 / 0.3333 | 0.7071 / 0.7070 | 0.8752 / 0.8738  |

Bootstrap CIs use 10,000 resamples and can differ in the third decimal between `compare.py` and `paired_comparison.py` (different seeds). Point values are identical.

## Additional documentation

### Repository structure

| Folder / file                       | Contents                                                                       |
| ----------------------------------- | ------------------------------------------------------------------------------ |
| `reproduce.sh`                    | Single command that regenerates the main results                               |
| `src/data.py`                     | Data loaders for the three tasks and a seeded stratified sampler               |
| `src/compare.py`                  | Test-set table, bootstrap CIs, confusion matrices, macro-F1 figure             |
| `src/paired_comparison.py`        | Paired LR vs Claude differences (bootstrap and McNemar)                        |
| `src/checks.py`                   | Label-noise, prompt-sensitivity and ablation checks                            |
| `src/llm_eval.py`                 | Claude prompts and evaluation (replies cached)                                 |
| `results/`                        | Saved predictions, LLM cache, run logs, and all generated tables and figures   |
| `notebooks/`                      | Exploration and data-processing notebooks                                      |
| `data/`                           | Data instructions (`data/README.md`); `data/sample/` holds 100-row samples |
| `reports/`                        | Figures and report material                                                    |
| `requirements.txt`                | Pinned Python dependencies                                                     |
| `AI_USE.md`, `CONTRIBUTIONS.md` | AI-use disclosure and contribution record                                      |
