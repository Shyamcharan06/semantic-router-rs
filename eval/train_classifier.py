"""Trains the router's linear probe (multinomial logistic regression) on
frozen MiniLM embeddings and writes config/classifier.json.

Training data (--train):
  combined (default)  the public train split from eval/build_dataset.py plus
                      the category `examples` in routes.example.yaml (x5).
                      eval/compare_models.py showed this is the only regime
                      that does well on *both* test sets: config-only
                      training scored 94% on the hand-written set but 63% on
                      public prompts; public-only was 93% / 69%; combined is
                      92% / 89%.
  config              only the routes.yaml `examples` (60 prompts). Use this
                      if you change the category list, since the public
                      dataset's labels are fixed to the five shipped
                      categories.

Regularization strength C is chosen on held-out data, never on a test set:
5-fold CV for `config`; the public val split for `combined` (then refit on
train+val). For `combined` it also prints coverage/accuracy at several
confidence thresholds on the val split, from a model fit on train only, to
help set routing.confidence_threshold.

Embeddings come from the *running* router's /embed endpoint rather than a
second copy of the model in Python, so there's exactly one embedding
implementation in the project and the two can't silently drift apart.

Usage:
    python eval/train_classifier.py [--train combined|config]
                                     [--router-url http://127.0.0.1:8088]
                                     [--config config/routes.example.yaml]
                                     [--out config/classifier.json]
"""

import argparse
import json
from pathlib import Path

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import PredefinedSplit, StratifiedKFold

from compare_models import DATA, ROOT, SEED, Embedder, config_examples, load_jsonl

# sklearn 1.8+ deprecation noise (elastic-net mixing, fitted-attribute layout);
# irrelevant here: plain L2, and we only read C_, coef_, intercept_.
warnings.filterwarnings("ignore", message=".*(l1_ratios|use_legacy_attributes).*", category=FutureWarning)

CONFIG_WEIGHT = 5  # see compare_models.py docstring for how this was chosen
THRESHOLDS = [0.0, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]


def threshold_table(X_tr, y_tr, X_val, y_val, C) -> None:
    clf = LogisticRegression(C=C, max_iter=3000).fit(X_tr, y_tr)
    proba = clf.predict_proba(X_val)
    conf, pred = proba.max(axis=1), clf.classes_[proba.argmax(axis=1)]
    print("\nthreshold on val split (model fit on train only); below threshold -> default backend")
    print(f"  {'threshold':>9s} {'routed':>8s} {'accuracy of routed':>19s} {'overall correct':>16s}")
    for t in THRESHOLDS:
        routed = conf >= t
        acc_routed = (pred[routed] == y_val[routed]).mean() if routed.any() else float("nan")
        overall = ((pred == y_val) & routed).mean()
        print(f"  {t:>9.2f} {routed.mean():>8.1%} {acc_routed:>19.1%} {overall:>16.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", choices=["combined", "config"], default="combined")
    parser.add_argument("--router-url", default="http://127.0.0.1:8088")
    parser.add_argument("--config", default=str(ROOT / "config" / "routes.example.yaml"))
    parser.add_argument("--out", default=str(ROOT / "config" / "classifier.json"))
    args = parser.parse_args()

    examples = config_examples(Path(args.config))
    labels = sorted({r["category"] for r in examples})
    # Assumes >2 categories: sklearn's binary LogisticRegression only stores
    # one coefficient row (for the positive class), which the per-label
    # export below doesn't handle. Every category set in this repo has 5.
    if len(labels) < 3:
        raise SystemExit("train_classifier.py assumes 3+ categories (binary logistic regression needs different handling)")

    embed = Embedder(args.router_url)

    if args.train == "config":
        rows = examples
        X, y = embed([r["prompt"] for r in rows]), np.array([r["category"] for r in rows])
        # 60 examples in 384 dimensions is badly underdetermined: a weakly
        # regularized fit (sklearn's C=1.0 default) separates the training
        # set perfectly but scored 7% held out. CV picks C properly.
        clf = LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 20), cv=StratifiedKFold(5, shuffle=True, random_state=SEED), max_iter=3000, scoring="accuracy"
        ).fit(X, y)
    else:
        if not (DATA / "public_train.jsonl").exists():
            raise SystemExit("eval/data/ not built: run eval/build_dataset.py first (or use --train config)")
        train, val = load_jsonl(DATA / "public_train.jsonl"), load_jsonl(DATA / "public_val.jsonl")
        public_labels = sorted({r["category"] for r in train})
        if public_labels != labels:
            raise SystemExit(
                f"routes.yaml categories {labels} don't match the public dataset's {public_labels}; "
                "retrain with --train config"
            )
        train = train + examples * CONFIG_WEIGHT
        rows = train + val
        X, y = embed([r["prompt"] for r in rows]), np.array([r["category"] for r in rows])
        clf = LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 16), cv=PredefinedSplit([-1] * len(train) + [0] * len(val)), max_iter=3000, scoring="accuracy"
        ).fit(X, y)
        threshold_table(X[: len(train)], y[: len(train)], X[len(train) :], y[len(train) :], clf.C_[0])
    embed.save()

    print(f"\nchosen C: {clf.C_[0]:.4g}")
    # Re-index by name into our own `labels` order rather than relying on
    # clf.classes_ and `labels` happening to sort identically.
    row = {label: i for i, label in enumerate(clf.classes_)}
    out = {
        "labels": labels,
        "weights": [clf.coef_[row[l]].tolist() for l in labels],
        "bias": [float(clf.intercept_[row[l]]) for l in labels],
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}: {len(labels)} labels, trained on {len(rows)} prompts ({args.train})")
    print("held-out accuracy: run eval/run_eval.py against a router with routing.strategy: classifier")


if __name__ == "__main__":
    main()
