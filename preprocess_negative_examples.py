"""
Batch wrapper: preprocesses ENHANCED BioC JSON files (with synthetic negative
examples added by negative_examples_generation.ipynb) for both train and test
across the 1to1, 2to1, 3to1 ratios.

This is a thin convenience layer around preprocess.py — it just loops over the
6 enhanced JSON files. For single-file processing use preprocess.py directly.

CLI:
    python preprocess_negative_examples.py
    python preprocess_negative_examples.py --base-dir /path/to/project --ratios 1to1 2to1
    python preprocess_negative_examples.py --quiet

Pipeline (full Stage 1 + Stage 3 sequence):
    # Stage 1 — raw → preprocessed (positives only):
    python preprocess.py --input Data/biored_data/Train.BioC.JSON --output Data/train_preprocessed.csv
    python preprocess.py --input Data/biored_data/Test.BioC.JSON  --output Data/test_preprocessed.csv

    # Stage 2 — run negative_examples_generation.ipynb (produces Enhanced JSONs)

    # Stage 3 — enhanced → preprocessed (with negatives), all ratios:
    python preprocess_negative_examples.py
"""

import argparse
import os
from pathlib import Path

from preprocess import preprocess_single


# =============================================================================
# Batch logic
# =============================================================================

def process_enhanced_ratios(base_dir, ratios=("1to1", "2to1", "3to1"), verbose=True):
    """Batch-process the 3 enhanced ratio JSONs (train + test).

    Writes:
        preprocessed/train/train_preprocessed_<ratio>.csv
        preprocessed/test/test_preprocessed_<ratio>.csv
    """
    base = Path(base_dir)
    plan = [
        ("train", base / "negative_examples" / "train_negative_examples",
                  base / "preprocessed" / "train"),
        ("test",  base / "negative_examples" / "test_negative_examples",
                  base / "preprocessed" / "test"),
    ]

    summary = {"train": {}, "test": {}}

    for split, in_dir, out_dir in plan:
        if verbose:
            print(f"\n{'='*70}")
            print(f"BATCH — {split.upper()}")
            print(f"  input dir  : {in_dir}")
            print(f"  output dir : {out_dir}")
            print(f"{'='*70}")
        for ratio in ratios:
            in_file = in_dir / f"{split.capitalize()}.BioC.Enhanced_{ratio}.JSON"
            out_file = out_dir / f"{split}_preprocessed_{ratio}.csv"
            if not in_file.exists():
                if verbose:
                    print(f"  [SKIP] not found: {in_file}")
                continue
            if verbose:
                print(f"\n[{split}/{ratio}]")
            df = preprocess_single(in_file, out_file, verbose=verbose)
            summary[split][ratio] = {
                "input": str(in_file),
                "output": str(out_file),
                "rows": len(df),
                "documents": df["doc_id"].nunique(),
                "relations": df["relation_type"].value_counts().to_dict(),
            }
    return summary


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Batch-preprocess ENHANCED BioC JSON files at all 3 ratios.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help=("Project base directory. Defaults to the directory containing this script."),
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        default=["1to1", "2to1", "3to1"],
        help="Which enhanced ratios to process. Default: all three.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    args = parser.parse_args()

    base = args.base_dir or os.path.dirname(os.path.abspath(__file__))
    verbose = not args.quiet

    if verbose:
        print(f"=" * 70)
        print(f"BATCH ENHANCED-RATIOS preprocessing")
        print(f"  base_dir : {base}")
        print(f"  ratios   : {args.ratios}")
        print(f"=" * 70)

    process_enhanced_ratios(base, ratios=args.ratios, verbose=verbose)


if __name__ == "__main__":
    main()
