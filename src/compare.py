# python -m src.compare
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

RESULTS = Path(__file__).resolve().parents[1] / "results"
N_BOOT, SEED, BATCH = 10000, 0, 500

LABELS = {
    "LD": ["Cantonese", "Mandarin", "corrupted"],
    "sentiment": ["smile", "ok", "cry"],
    "NLI": ["entailment", "not_entailment"],
}

def change_names(df):
    # LLM stores labels as name while files save as integer
    for col in ["gold", "pred"]:
        df[col] = [LABELS[t][v] if isinstance(v, (int, np.integer)) else v
                   for t, v in zip(df["task"], df[col])]
    return df

def load(path, default_model=None):
    df = pd.read_json(path, lines=True)
    if "model" not in df:
        df["model"] = default_model
    return change_names(df[["task", "model", "gold", "pred"]].copy())


base = load(RESULTS / "baseline_test_preds.jsonl")
llm = load(RESULTS / "llm_test_preds.jsonl", "claude-haiku-4-5")
df = pd.concat([base, llm], ignore_index=True)
print("Models that were found:", df["model"].unique())


def fmt(point, lo, hi):
    return f"{point:.4f} [{lo:.4f}, {hi:.4f}]"


def bootstrap(gold_i, pred_i, k, idx):
    """Accuracy and macro-F1 for each resample in idx (batch, n).
    Predictions outside the real labels (e.g. UNPARSED) are index k and count as errors.
    Same definition as f1_score(labels=names, average='macro', zero_division=0)."""
    b = idx.shape[0]
    code = gold_i[idx] * (k + 1) + pred_i[idx]
    code += (np.arange(b) * k * (k + 1))[:, None]
    cm = np.bincount(code.ravel(), minlength=b * k * (k + 1)).reshape(b, k, k + 1)
    tp = np.stack([cm[:, c, c] for c in range(k)], axis=1)
    fn = cm.sum(axis=2) - tp
    fp = cm.sum(axis=1)[:, :k] - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean(axis=1)
    acc = tp.sum(axis=1) / idx.shape[1]
    return acc, f1


rng = np.random.default_rng(SEED)
rows = []
for task, tdf in df.groupby("task", sort=False):
    models = {m: g.reset_index(drop=True) for m, g in tdf.groupby("model", sort=False)}

    golds = [g["gold"].tolist() for g in models.values()]
    assert all(x == golds[0] for x in golds), f"{task}: models not scored on the same rows"

    gold = np.array(golds[0])
    n, task_labels = len(gold), sorted(set(gold))
    k = len(task_labels)
    to_i = {lab: i for i, lab in enumerate(task_labels)}
    gold_i = np.array([to_i[x] for x in gold])
    preds_i = {m: np.array([to_i.get(x, k) for x in g["pred"]]) for m, g in models.items()}

    acc_b = {m: [] for m in models}
    f1_b = {m: [] for m in models}
    for start in range(0, N_BOOT, BATCH):
        idx = rng.integers(0, n, (min(BATCH, N_BOOT - start), n))   # same resamples for every model
        for m in models:
            a, f = bootstrap(gold_i, preds_i[m], k, idx)
            acc_b[m].append(a)
            f1_b[m].append(f)

    for m, g in models.items():
        pred = g["pred"].to_numpy()
        a_lo, a_hi = np.percentile(np.concatenate(acc_b[m]), [2.5, 97.5])
        f_lo, f_hi = np.percentile(np.concatenate(f1_b[m]), [2.5, 97.5])
        f1_point = f1_score(gold, pred, labels=task_labels, average="macro", zero_division=0)
        rows.append({
            "task": task, "model": m, "n": n,
            "accuracy": fmt(accuracy_score(gold, pred), a_lo, a_hi),
            "macro_f1": fmt(f1_point, f_lo, f_hi),
            "f1": f1_point, "f1_lo": f_lo, "f1_hi": f_hi,
        })

table = pd.DataFrame(rows)
table.to_csv(RESULTS / "comparison.csv", index=False)

# Markdown version of the main table
show = table[["task", "model", "n", "accuracy", "macro_f1"]]
print("| " + " | ".join(show.columns) + " |")
print("|" + "---|" * len(show.columns))
for r in show.itertuples(index=False):
    print("| " + " | ".join(map(str, r)) + " |")


# Confusion matrices (row-normalised; each row is the gold label)
def plot_confusion_matrix(y_true, y_pred, labels, group, out_path=None):
    if "UNPARSED" in set(y_pred):
        labels = labels + ["UNPARSED"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = np.nan_to_num(confusion_matrix(y_true, y_pred, labels=labels, normalize="true"))

    disp = ConfusionMatrixDisplay(cm_norm, display_labels=labels)
    disp.plot(cmap="Blues", values_format=".2f")
    plt.title(f"Confusion Matrix for {group}")
    if out_path:
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\n{group}\nConfusion Matrix:\n", cm)
    print("Accuracy:", np.trace(cm) / cm.sum())
    p, r, _, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    for lab, p_, r_, s_ in zip(labels, p, r, support):
        print(f"{lab}: Precision: {p_:.3f}, Recall: {r_:.3f}, Support: {s_}")


for task, labels in LABELS.items():
    for m in ["char_tfidf_logistic_regression", "claude-haiku-4-5"]:
        d = df[(df["task"] == task) & (df["model"] == m)]
        assert len(d) > 0, f"No rows were found for {task} / {m}"
        plot_confusion_matrix(d["gold"], d["pred"], labels, f"{task} - {m}",
                              RESULTS / f"confusion_matrix_{task}_{m}.png")

# Generate main figure
fig, ax = plt.subplots(figsize=(8, 4))
tasks, model_names = table["task"].unique(), table["model"].unique()
w = 0.8 / len(model_names)
for j, m in enumerate(model_names):
    d = table[table["model"] == m].set_index("task").loc[tasks]
    ax.bar(np.arange(len(tasks)) + j * w, d["f1"], w, label=m, capsize=3,
           yerr=[d["f1"] - d["f1_lo"], d["f1_hi"] - d["f1"]])
ax.set_xticks(np.arange(len(tasks)) + w * (len(model_names) - 1) / 2)
ax.set_xticklabels(tasks)
ax.set_ylabel("Macro-F1")
ax.legend()

# Clean up labels and axis
FIXED_LABELS = {"majority_class": "Majority class",
          "char_tfidf_logistic_regression": "TF-IDF logistic regression",
          "claude-haiku-4-5": "Claude Haiku 4.5"}
TASK_NAMES = {"LD": "Language Detection", "sentiment": "Sentiment", "NLI": "NLI"}
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, [FIXED_LABELS.get(l, l) for l in labels], loc="upper left")
ax.set_xticklabels([TASK_NAMES.get(t, t) for t in tasks])
ax.set_ylim(0, 1)
ax.set_title("Test macro-F1 by model and task (95% bootstrap CI)")

fig.savefig(RESULTS / "main_macro_f1.png", dpi=200, bbox_inches="tight")
plt.close(fig)