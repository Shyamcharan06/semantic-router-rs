"""Learning curve: routing accuracy vs. labeled examples per category.

Answers "when does training a classifier start paying off over zero-training
similarity routing, and does boosting catch up with more data?" by
subsampling the public train split (eval/build_dataset.py) at increasing
sizes and scoring on both test sets.

  * Each size is repeated over 5 random stratified subsamples (once at the
    full size); the line is the mean, the band is min..max across repeats.
  * Hyperparameters are fixed (logistic regression's C is still chosen by
    inner CV on each subsample), so nothing is tuned on a test set.
  * Similarity routing uses the subsample as its category examples, exactly
    as if they were pasted into routes.yaml.

Writes docs/learning_curve.png and eval/data/learning_curve.json.

Usage:
    python eval/learning_curve.py [--router-url http://127.0.0.1:8088]
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from compare_models import DATA, ROOT, SEED, Embedder, load_jsonl, similarity_predict

SIZES = [6, 12, 25, 50, 100, 200, 400]  # per category; 12 = what routes.yaml ships with
REPEATS = 5

# Fixed categorical order (dataviz reference palette, light mode, slots 1-4).
SERIES = {
    "cosine similarity": "#257de0",
    "logistic regression": "#f47230",
    "MLP": "#00b894",
    "XGBoost": "#f2a600",
}


def make_models(n_per_class):
    folds = min(5, n_per_class)
    return {
        "logistic regression": LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 12),
            cv=StratifiedKFold(folds, shuffle=True, random_state=SEED),
            max_iter=3000,
        ),
        "MLP": MLPClassifier(hidden_layer_sizes=(128,), alpha=1.0, max_iter=3000, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=2, learning_rate=0.1, colsample_bytree=0.3,
            tree_method="hist", random_state=SEED, n_jobs=-1, verbosity=0,
        ),
    }


def stratified_subsample(y, n_per_class, rng):
    return np.concatenate([rng.choice(np.flatnonzero(y == c), n_per_class, replace=False) for c in np.unique(y)])


def plot(results, out_path):
    tests = list(next(iter(results.values())).keys())
    fig, axes = plt.subplots(1, len(tests), figsize=(11, 4.4), sharey=True)
    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    for ax, test in zip(axes, tests):
        for name, color in SERIES.items():
            pts = results[name][test]
            x = [p["n"] for p in pts]
            mean = np.array([p["mean"] for p in pts]) * 100
            lo = np.array([p["min"] for p in pts]) * 100
            hi = np.array([p["max"] for p in pts]) * 100
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.minorticks_off()
        ax.set_title(test, color=text, fontsize=11, loc="left")
        ax.set_xlabel("labeled examples per category (log scale)", color=muted, fontsize=9)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(muted)
        ax.tick_params(colors=muted, labelsize=9, length=0)
        ax.axvline(12, color=muted, linewidth=1, linestyle=(0, (2, 3)), zorder=1)
        ax.annotate("routes.yaml size", xy=(12, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -4), textcoords="offset points", fontsize=8, color=muted, va="top")
    axes[0].set_ylabel("accuracy (%)", color=muted, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(SERIES), frameon=False,
               fontsize=9, labelcolor=text, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Routing accuracy vs. training data (frozen MiniLM embeddings)",
                 x=0.01, ha="left", color=text, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out_path, dpi=160, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--router-url", default="http://127.0.0.1:8088")
    args = parser.parse_args()

    if not (DATA / "public_train.jsonl").exists():
        raise SystemExit("eval/data/ not built yet: run eval/build_dataset.py first")
    embed = Embedder(args.router_url)
    train = load_jsonl(DATA / "public_train.jsonl")
    enc = LabelEncoder().fit([r["category"] for r in train])
    X = embed([r["prompt"] for r in train])
    y = enc.transform([r["category"] for r in train])
    tests = {}
    for name, path in [("public test (n=500)", DATA / "public_test.jsonl"),
                       ("hand-written (n=100)", ROOT / "eval" / "dataset.jsonl")]:
        rows = load_jsonl(path)
        tests[name] = (embed([r["prompt"] for r in rows]), enc.transform([r["category"] for r in rows]))
    embed.save()

    rng = np.random.default_rng(SEED)
    max_n = min(np.bincount(y))
    # scores[model][test][size] = list of accuracies across repeats
    scores = {m: {t: {} for t in tests} for m in SERIES}
    for n in [s for s in SIZES if s <= max_n]:
        for _ in range(1 if n == max_n else REPEATS):
            idx = stratified_subsample(y, n, rng)
            Xs, ys = X[idx], y[idx]
            preds = {"cosine similarity": {t: similarity_predict(Xs, ys, Xt) for t, (Xt, _) in tests.items()}}
            for name, model in make_models(n).items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(Xs, ys)
                preds[name] = {t: model.predict(Xt) for t, (Xt, _) in tests.items()}
            for name in SERIES:
                for t, (_, yt) in tests.items():
                    scores[name][t].setdefault(n, []).append(float((preds[name][t] == yt).mean()))
        print(f"  n={n}/category: " + ", ".join(
            f"{m} {np.mean(scores[m]['public test (n=500)'][n]):.1%}" for m in SERIES))

    results = {
        m: {t: [{"n": n, "mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                for n, v in sorted(per.items())] for t, per in by_test.items()}
        for m, by_test in scores.items()
    }
    (DATA / "learning_curve.json").write_text(json.dumps(results, indent=2))
    out = ROOT / "docs" / "learning_curve.png"
    plot(results, out)
    print(f"\nwrote {out}")

    print(f"\n{'model':22s}" + "".join(f"{t:>24s}" for t in tests))
    for n in sorted(scores["MLP"]["public test (n=500)"]):
        print(f"n={n:<4d}")
        for m in SERIES:
            print(f"  {m:20s}" + "".join(f"{np.mean(scores[m][t][n]):>24.1%}" for t in tests))


if __name__ == "__main__":
    main()
