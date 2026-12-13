"""Builds a larger labeled routing dataset from public Hugging Face datasets.

The hand-written eval/dataset.jsonl (100 prompts) is too small to tell
classifiers apart: at ~90% accuracy its 95% margin of error is about
+/-6 points. This script maps public datasets onto the router's five
categories and writes balanced train/val/test splits to eval/data/.

Labels come from each source's own metadata (weak supervision), not from
reading every prompt, so expect some label noise -- see README for the
measured audit. Sources were chosen and filtered to reduce two problems:

  * Label noise. Dolly's `creative_writing` tag is unreliable ("How to
    prevent the extinction of the human species?"), so only instructions
    that start with a writing verb are kept. Many MMLU-Pro `business`
    questions are arithmetic word problems that belong in math, so only
    business questions without digits are kept.
  * Source-style shortcuts. If every category came from a different source,
    a model could learn "exam-question formatting = law" instead of the
    task. MMLU-Pro exam questions are therefore spread across three
    categories (coding, math, business_legal) rather than one. Test-set
    accuracy is also reported per source by compare_models.py, and the
    hand-written dataset.jsonl stays as an independent second test set.

Each source is shuffled with a fixed seed, so the output is reproducible.
eval/data/ is gitignored (the sources have their own licenses); rerun
this script to regenerate it.

Usage:
    python eval/build_dataset.py [--per-category 600] [--out-dir eval/data]
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).parent.parent
SEED = 0
MAX_CHARS = 1000  # drop very long prompts (mostly MMLU-Pro law fact patterns)

CREATIVE_VERBS = re.compile(
    r"^\s*(write|compose|create|draft|imagine|invent|pretend|describe a|"
    r"tell me a (story|tale)|come up with a (story|poem)|give me a (poem|story|haiku|limerick))",
    re.I,
)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_writingprompt(text: str) -> str:
    """WritingPrompts is detokenized Reddit text: '[ WP ] You 're ...'."""
    text = re.sub(r"^\s*\[\s*\w+\s*\]\s*", "", text)
    text = text.replace("``", '"').replace("''", '"')
    text = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    text = re.sub(r" ([.,!?;:])", r"\1", text)
    return clean(text)


def load_sources() -> dict[str, list[tuple[str, str]]]:
    """Returns {category: [(prompt, source_name), ...]}, unbalanced and unshuffled."""
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    gsm8k = load_dataset("openai/gsm8k", "main", split="train")
    code = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    wp = load_dataset("euclaise/writingprompts", split="train")

    def mmlu_cat(cat, keep=lambda q: True):
        return [r["question"] for r in mmlu if r["category"] == cat and keep(r["question"])]

    def dolly_cat(cat, keep=lambda q: True):
        return [r["instruction"] for r in dolly if r["category"] == cat and keep(r["instruction"])]

    # Take only a slice of WritingPrompts (272k rows) -- plenty, and fast.
    wp_prompts = [
        clean_writingprompt(p)
        for p in wp.select(range(20_000))["prompt"]
        if p.lstrip().startswith("[ WP ]")
    ]

    # (texts, source name, cap) per category. Caps keep any one source from
    # dominating a category; they sum to more than --per-category so a short
    # source doesn't leave a category under-filled.
    return {
        "coding": [
            ([r["instruction"] for r in code if not r["input"].strip()], "codealpaca", 450),
            (mmlu_cat("computer science"), "mmlu_pro:computer_science", 200),
        ],
        "math_reasoning": [
            (gsm8k["question"], "gsm8k", 350),
            (mmlu_cat("math"), "mmlu_pro:math", 350),
        ],
        "business_legal": [
            (mmlu_cat("law"), "mmlu_pro:law", 500),
            (mmlu_cat("business", keep=lambda q: not re.search(r"\d", q)), "mmlu_pro:business", 150),
        ],
        "creative_writing": [
            (dolly_cat("creative_writing", keep=CREATIVE_VERBS.search), "dolly:creative_writing", 300),
            (wp_prompts, "writingprompts", 400),
        ],
        "general_chat": [
            (dolly_cat("brainstorming"), "dolly:brainstorming", 250),
            (dolly_cat("general_qa"), "dolly:general_qa", 250),
            (dolly_cat("open_qa"), "dolly:open_qa", 250),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-category", type=int, default=600)
    parser.add_argument("--out-dir", default=str(ROOT / "eval" / "data"))
    args = parser.parse_args()

    # Anything already used by the router or the hand-written eval set is
    # excluded, so the public splits never overlap them.
    import yaml

    config = yaml.safe_load((ROOT / "config" / "routes.example.yaml").read_text())
    handwritten = [json.loads(l)["prompt"] for l in (ROOT / "eval" / "dataset.jsonl").read_text().splitlines() if l.strip()]
    seen = {clean(t).lower() for c in config["categories"] for t in c["examples"]}
    seen |= {clean(t).lower() for t in handwritten}

    rng = random.Random(SEED)
    rows = []
    for category, sources in load_sources().items():
        picked = []
        for texts, source, cap in sources:
            texts = [clean(t) for t in texts]
            texts = [t for t in texts if 15 <= len(t) <= MAX_CHARS]
            rng.shuffle(texts)
            taken = 0
            for t in texts:
                if taken == cap:
                    break
                if t.lower() in seen:
                    continue
                seen.add(t.lower())
                picked.append({"prompt": t, "category": category, "source": source})
                taken += 1
        rng.shuffle(picked)
        if len(picked) < args.per_category:
            raise SystemExit(f"only {len(picked)} prompts available for {category}")
        rows.extend(picked[: args.per_category])

    # Split 4:1:1 within each (category, source) group, so every split has
    # the same source mix -- otherwise per-source test accuracy is meaningless.
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["category"], r["source"]), []).append(r)
    splits = {"train": [], "val": [], "test": []}
    for group in groups.values():
        n = len(group)
        n_val = n_test = round(n / 6)
        splits["test"].extend(group[:n_test])
        splits["val"].extend(group[n_test : n_test + n_val])
        splits["train"].extend(group[n_test + n_val :])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        rng.shuffle(split)
        path = out / f"public_{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in split), encoding="utf-8")
        print(f"wrote {path} ({len(split)} rows)")

    print("\nper category / source (all splits):")
    for (category, source), n in sorted(Counter((r["category"], r["source"]) for r in rows).items()):
        print(f"  {category:18s} {source:28s} {n}")


if __name__ == "__main__":
    main()
