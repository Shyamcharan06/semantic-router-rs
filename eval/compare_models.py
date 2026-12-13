"""Offline comparison of classifier heads on frozen MiniLM embeddings.

Three training regimes (--train):
  config  the 60 category `examples` in config/routes.example.yaml -- what
          the router actually ships with. Hyperparameters picked by 5-fold
          CV on those 60.
  public  the 2,000-prompt train split built by eval/build_dataset.py.
          Hyperparameters picked on the 500-prompt val split, then each
          model is refit on train+val.
  combined  public train + the 60 config examples (x5), tuned the same way.
          The 5x weight was picked by looking at hand-written accuracy
          (1x: 79%, 5x: 89%, 20x: 89% for logistic regression), so that
          test set is slightly optimistic for this regime.

Every model is scored on two test sets, each touched once at the end:
  * eval/data/public_test.jsonl -- 500 prompts, same sources as public train
    (in-distribution for --train public). Skipped if not built yet.
  * eval/dataset.jsonl -- the 100 hand-written prompts, a different source
    from everything else, so it shows whether a model transfers or just
    learned dataset-specific style.

Methodology, to keep the comparison honest:
  * The headline number is *argmax* accuracy (no confidence threshold). The
    router's confidence_threshold was tuned on the hand-written set itself,
    and probability scales differ wildly between model families (AdaBoost's
    are squashed toward uniform), so one fixed threshold wouldn't be fair.
  * Each model gets a paired-bootstrap 95% CI on its accuracy difference
    vs. logistic regression; if that interval straddles 0, it's noise.

Embeddings come from the running router's /embed endpoint, same as
train_classifier.py, so there is one embedding implementation in the
project. They're cached in eval/data/embedding_cache.npz.

Usage:
    python eval/compare_models.py [--train config|public] [--router-url http://127.0.0.1:8088]
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import requests
import yaml
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).parent.parent
DATA = ROOT / "eval" / "data"
CACHE = DATA / "embedding_cache.npz"
SEED = 0
BASELINE = "logistic regression (current)"
SIMILARITY = "cosine similarity (current default)"


# ---------------------------------------------------------------- data


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def config_examples(path: Path) -> list[dict]:
    config = yaml.safe_load(path.read_text())
    return [
        {"prompt": ex, "category": c["name"], "source": "config"}
        for c in config["categories"]
        for ex in c["examples"]
    ]


class Embedder:
    """Calls the router's /embed, with an on-disk cache keyed by exact text."""

    def __init__(self, router_url: str):
        self.url = router_url
        self.cache: dict[str, np.ndarray] = {}
        if CACHE.exists():
            z = np.load(CACHE, allow_pickle=False)
            self.cache = dict(zip(z["texts"].tolist(), z["vectors"]))
        self.dirty = False

    def __call__(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            try:
                requests.get(f"{self.url}/healthz", timeout=5).raise_for_status()
            except requests.RequestException as e:
                raise SystemExit(f"Router not reachable at {self.url}: {e}\nStart it first (see README).")
            print(f"  embedding {len(missing)} new prompts via {self.url}/embed ...")
            for t in missing:
                resp = requests.get(f"{self.url}/embed", params={"q": t}, timeout=30)
                resp.raise_for_status()
                self.cache[t] = np.asarray(resp.json()["embedding"], dtype=np.float32)
            self.dirty = True
        return np.stack([self.cache[t] for t in texts])

    def save(self) -> None:
        if self.dirty:
            DATA.mkdir(parents=True, exist_ok=True)
            texts = list(self.cache)
            np.savez(CACHE, texts=np.array(texts), vectors=np.stack([self.cache[t] for t in texts]))


# ---------------------------------------------------------------- models


def models(cv):
    """Every non-trivial hyperparameter is chosen by `cv`, which never sees a test set."""

    def tuned(estimator, grid):
        return GridSearchCV(estimator, grid, cv=cv, scoring="accuracy", n_jobs=-1)

    return {
        BASELINE: LogisticRegressionCV(Cs=np.logspace(-3, 2, 16), cv=cv, max_iter=3000),
        "linear SVM": tuned(SVC(kernel="linear", random_state=SEED), {"C": np.logspace(-3, 2, 11)}),
        "RBF SVM": tuned(
            SVC(kernel="rbf", random_state=SEED),
            {"C": np.logspace(-1, 2, 7), "gamma": ["scale", 0.5, 1.0, 2.0]},
        ),
        "kNN (cosine)": tuned(
            KNeighborsClassifier(metric="cosine"),
            {"n_neighbors": [1, 3, 5, 7, 15], "weights": ["uniform", "distance"]},
        ),
        "shrinkage LDA": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "MLP (1 hidden layer)": tuned(
            MLPClassifier(max_iter=3000, early_stopping=False, random_state=SEED),
            {"hidden_layer_sizes": [(32,), (128,)], "alpha": [1e-3, 1e-1, 1.0, 10.0]},
        ),
        "random forest": tuned(
            RandomForestClassifier(n_estimators=500, random_state=SEED),
            {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 3]},
        ),
        "AdaBoost (stumps)": tuned(
            AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), random_state=SEED),
            {"n_estimators": [100, 300], "learning_rate": [0.1, 0.5, 1.0]},
        ),
        "XGBoost": tuned(
            XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=1, verbosity=0),
            {
                "n_estimators": [100, 300],
                "max_depth": [2, 4],
                "learning_rate": [0.05, 0.2],
                "colsample_bytree": [0.3, 1.0],
            },
        ),
    }


def similarity_predict(X_train, y_train, X_test):
    """The router's zero-training strategy: max cosine vs. each category's examples."""
    sims = X_test @ X_train.T  # embeddings are already L2-normalized by the router
    classes = np.unique(y_train)
    per_class = np.stack([sims[:, y_train == c].max(axis=1) for c in classes], axis=1)
    return classes[per_class.argmax(axis=1)]


# ---------------------------------------------------------------- reporting


def paired_bootstrap_ci(correct_a, correct_b, n_boot=10_000):
    """95% CI for accuracy(a) - accuracy(b), resampling the same prompts for both."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(correct_a), size=(n_boot, len(correct_a)))
    diffs = correct_a[idx].mean(axis=1) - correct_b[idx].mean(axis=1)
    return np.percentile(diffs, [2.5, 97.5])


def cell(correct, baseline) -> str:
    acc = f"{correct.mean():.1%}"
    if correct is baseline:
        return f"{acc}  (baseline)".ljust(28)
    lo, hi = paired_bootstrap_ci(correct, baseline)
    return f"{acc}  {correct.mean() - baseline.mean():+.1%} [{lo:+.1%}, {hi:+.1%}]".ljust(28)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", choices=["config", "public", "combined"], default="config")
    parser.add_argument("--router-url", default="http://127.0.0.1:8088")
    parser.add_argument("--config", default=str(ROOT / "config" / "routes.example.yaml"))
    args = parser.parse_args()

    embed = Embedder(args.router_url)

    if args.train == "config":
        train = config_examples(Path(args.config))
        fit_rows, cv = train, StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    else:
        if not (DATA / "public_train.jsonl").exists():
            raise SystemExit("eval/data/ not built yet: run eval/build_dataset.py first")
        train, val = load_jsonl(DATA / "public_train.jsonl"), load_jsonl(DATA / "public_val.jsonl")
        if args.train == "combined":
            # The public sources lack short conceptual requests ("Prove the
            # Pythagorean theorem", "Draft an NDA"); the config examples fill
            # that gap. Repeated 5x so 60 examples aren't drowned out by 2,000.
            train = train + config_examples(Path(args.config)) * 5
        # Tune on val only (fold -1 = always train, 0 = the single val fold);
        # GridSearchCV / LogisticRegressionCV then refit on train+val.
        fit_rows = train + val
        cv = PredefinedSplit([-1] * len(train) + [0] * len(val))

    test_sets = {}
    if (DATA / "public_test.jsonl").exists():
        test_sets["public test (n=500)"] = load_jsonl(DATA / "public_test.jsonl")
    test_sets["hand-written (n=100)"] = load_jsonl(ROOT / "eval" / "dataset.jsonl")

    enc = LabelEncoder().fit([r["category"] for r in fit_rows])
    X_fit = embed([r["prompt"] for r in fit_rows])
    y_fit = enc.transform([r["category"] for r in fit_rows])
    tests = {
        name: (embed([r["prompt"] for r in rows]), enc.transform([r["category"] for r in rows]), rows)
        for name, rows in test_sets.items()
    }
    embed.save()
    print(f"training on {len(fit_rows)} prompts ({args.train})")

    # results[model][test set] = boolean array of per-prompt correctness
    results: dict[str, dict[str, np.ndarray]] = {}
    # Similarity routing uses only the training examples (not val), exactly
    # as if they were pasted into routes.yaml as category examples.
    X_sim = embed([r["prompt"] for r in train])
    y_sim = enc.transform([r["category"] for r in train])
    results[SIMILARITY] = {n: similarity_predict(X_sim, y_sim, X) == y for n, (X, y, _) in tests.items()}

    for name, model in models(cv).items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_fit, y_fit)
        results[name] = {n: model.predict(X) == y for n, (X, y, _) in tests.items()}
        params = getattr(model, "best_params_", None)
        print(f"  fit {name}" + (f"  best={params}" if params else ""))

    first = next(iter(tests))
    order = sorted(results, key=lambda m: -results[m][first].mean())
    print()
    print(f"{'model':38s}" + "".join(f"{n:28s}" for n in tests))
    print(f"{'':38s}" + "".join(f"{'acc  vs. LR [95% CI]':28s}" for _ in tests))
    print("-" * (38 + 28 * len(tests)))
    for m in order:
        print(f"{m:38s}" + "".join(cell(results[m][n], results[BASELINE][n]) for n in tests))
    print("\nargmax accuracy, no confidence threshold; test sets never used for tuning or selection.")

    if "public test (n=500)" in tests:
        # Per-source accuracy exposes source-style shortcuts: a model that
        # learned "exam formatting" would ace mmlu_pro rows and fail others.
        _, _, rows = tests["public test (n=500)"]
        sources = sorted({r["source"] for r in rows})
        src = np.array([r["source"] for r in rows])
        show = [SIMILARITY, BASELINE, order[0] if order[0] not in (SIMILARITY, BASELINE) else order[1]]
        print("\nper-source accuracy on public test:")
        print(f"{'source':28s}{'n':>5s}" + "".join(f"{m[:22]:>24s}" for m in show))
        for s in sources:
            mask = src == s
            print(f"{s:28s}{mask.sum():>5d}" + "".join(f"{results[m]['public test (n=500)'][mask].mean():>24.0%}" for m in show))


if __name__ == "__main__":
    main()
