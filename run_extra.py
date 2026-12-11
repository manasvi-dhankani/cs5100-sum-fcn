"""Extra experiments: SumMe canonical reproduction and repeated seeds.

    python run_extra.py            # everything (about 15-25 minutes on CPU)
    python run_extra.py --quick    # one seed, split 0 only (smoke test)

1. SumMe canonical: train AND test on SumMe with the 5 standard splits
   (paper Table 2 reports 47.5% F1 for supervised SUM-FCN).
2. TVSum canonical repeated with 3 seeds, to measure run-to-run variation.

For every trained checkpoint it also scores the continuous-score rule, an
untrained network, random shot scores and equal shot scores, exactly like
run_project.py. Results go to runs_extra/ and never touch runs/.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from sum_fcn import SumFCN, evaluate, load_checkpoint, read_videos

DATASETS = {
    # name: (feature file, split file, annotator reduction)
    "SumMe": ("eccv16_dataset_summe_google_pool5.h5", "summe_splits.json", "max"),
    "TVSum": ("eccv16_dataset_tvsum_google_pool5.h5", "tvsum_splits.json", "mean"),
}
SEEDS = (5100, 5101, 5102)
VARIANTS = ("trained_hard", "trained_probability", "untrained_probability", "random", "equal")


def read_metrics(folder):
    return json.loads((folder / "metrics.json").read_text())


def run_one(dataset, split, seed, args, videos):
    features, splits, reduction = DATASETS[dataset]
    run = args.output / dataset.lower() / f"seed_{seed}" / f"split_{split}"
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("sum_fcn.py")), "train",
        "--data", str(args.data_dir / features), "--splits", str(args.data_dir / splits),
        "--output", str(run), "--split", str(split), "--epochs", "20", "--device", "cpu",
        "--label-mode", "keyframe", "--shot-mode", "hard", "--seed", str(seed),
        "--annotator-reduction", reduction,
    ], check=True)
    config = json.loads((run / "config.json").read_text())
    test = [videos[key] for key in config["test_keys"]]
    model, saved = load_checkpoint(run / "best.pt", "cpu")
    torch.manual_seed(seed)
    untrained = SumFCN(saved["input_dim"], saved["width"])
    evaluate(model, test, saved["steps"], "cpu", run / "probability", reduction, "probability", seed)
    evaluate(untrained, test, saved["steps"], "cpu", run / "untrained", reduction, "probability", seed)
    hard, prob, unt = (read_metrics(run / name) for name in ("test", "probability", "untrained"))
    return {
        "trained_hard": hard["mean_model_f1"],
        "trained_probability": prob["mean_model_f1"],
        "untrained_probability": unt["mean_model_f1"],
        "random": hard["mean_random_f1"],
        "equal": hard["mean_uniform_f1"],
        "selected_hard": hard["mean_selected_percent"],
        "selected_probability": prob["mean_selected_percent"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs_extra"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    seeds = SEEDS[:1] if args.quick else SEEDS
    splits = range(1) if args.quick else range(5)

    rows = []
    for dataset, (features, split_file, _) in DATASETS.items():
        if not (args.data_dir / split_file).is_file():
            sys.exit(f"Missing {args.data_dir / split_file}. See README.")
        videos = read_videos(args.data_dir / features, need_human=True)
        for seed in seeds:
            for split in splits:
                print(f"\n=== {dataset} | seed {seed} | split {split} ===", flush=True)
                rows.append({"dataset": dataset, "seed": seed, "split": split,
                             **run_one(dataset, split, seed, args, videos)})

    args.output.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with (args.output / "all_runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    # Average over the 5 splits within each seed, then mean and spread across seeds.
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "variant", "mean_f1", "std_across_seeds", "min_seed", "max_seed", "seeds"))
        print("\n" + "=" * 72)
        for dataset in DATASETS:
            for variant in (*VARIANTS, "selected_hard", "selected_probability"):
                per_seed = [np.mean([r[variant] for r in rows if r["dataset"] == dataset and r["seed"] == s])
                            for s in seeds]
                writer.writerow((dataset, variant, f"{np.mean(per_seed):.2f}", f"{np.std(per_seed):.2f}",
                                 f"{min(per_seed):.2f}", f"{max(per_seed):.2f}", len(per_seed)))
                print(f"{dataset:6s} {variant:24s} {np.mean(per_seed):6.2f}  +/- {np.std(per_seed):.2f}"
                      f"   (seeds: {', '.join(f'{v:.2f}' for v in per_seed)})")
    print(f"\nSaved {args.output / 'summary.csv'} and {args.output / 'all_runs.csv'}")


if __name__ == "__main__":
    main()
