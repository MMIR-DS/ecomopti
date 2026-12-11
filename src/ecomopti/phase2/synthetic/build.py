"""Build the reproducible Phase 2 synthetic prediction/survival laboratory."""
import argparse
from pathlib import Path

from .classification import write_classification_dataset
from .survival import write_survival_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.output_dir or (
        Path(__file__).resolve().parents[4] / "artifacts" / "phase2" / "synthetic"
    )
    write_classification_dataset(
        root / "classification", n=args.n, seed=args.seed,
        scenario="nonlinear_interaction",
    )
    write_survival_dataset(root / "survival_ph", n=args.n, seed=args.seed, scenario="weibull_ph")
    write_survival_dataset(
        root / "survival_non_ph", n=args.n, seed=args.seed + 1,
        scenario="weibull_non_ph",
    )
    print(f"Phase 2 synthetic datasets written to {root}")


if __name__ == "__main__":
    main()
