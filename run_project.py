"""Train and score the same checkpoint with two shot-selection rules."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import torch

from sum_fcn import SumFCN, evaluate, load_checkpoint, read_videos

TVSUM = "eccv16_dataset_tvsum_google_pool5.h5"
SUMME = "eccv16_dataset_summe_google_pool5.h5"
SEED = 5100
METRICS = ("mean_model_f1", "mean_random_f1", "mean_uniform_f1", "mean_selected_percent")


def read_metrics(folder):
    return json.loads((folder / "metrics.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--quick", action="store_true", help="Run TVSum split 0 and SumMe.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device("cpu")
    tvsum = read_videos(args.data_dir / TVSUM, need_human=True)
    summe = list(read_videos(args.data_dir / SUMME, need_human=True).values())
    trainer = Path(__file__).with_name("sum_fcn.py")
    table = []

    for split in range(1 if args.quick else 5):
        run = args.output / f"tvsum_split_{split}"
        subprocess.run([
            sys.executable, str(trainer), "train", "--data", str(args.data_dir / TVSUM),
            "--splits", str(args.data_dir / "tvsum_splits.json"), "--output", str(run),
            "--split", str(split), "--epochs", "20", "--device", "cpu",
            "--label-mode", "keyframe", "--shot-mode", "hard", "--seed", str(SEED),
        ], check=True)
        config = json.loads((run / "config.json").read_text())
        test = [tvsum[key] for key in config["test_keys"]]
        model, saved = load_checkpoint(run / "best.pt", device)
        torch.manual_seed(SEED)
        untrained = SumFCN(saved["input_dim"], saved["width"])

        print("Scoring the same checkpoint with frame probabilities", flush=True)
        evaluate(model, test, saved["steps"], device, run / "probability", "mean", "probability", SEED)
        print("Scoring an untrained model with frame probabilities", flush=True)
        evaluate(untrained, test, saved["steps"], device, run / "untrained", "mean", "probability", SEED)
        for variant, folder in (
            ("trained_hard", run / "test"), ("trained_probability", run / "probability"),
            ("untrained_probability", run / "untrained"),
        ):
            table.append(("TVSum", split, variant, read_metrics(folder)))

        if split == 0:
            print("Evaluating the TVSum split 0 checkpoint on SumMe", flush=True)
            for name, net, mode in (
                ("trained_hard", model, "hard"), ("trained_probability", model, "probability"),
                ("untrained_probability", untrained, "probability"),
            ):
                target = args.output / "summe" / name
                evaluate(net, summe, saved["steps"], device, target, "max", mode, SEED)
                table.append(("SumMe", split, name, read_metrics(target)))

    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "tvsum_split", "variant", *METRICS))
        for dataset, split, variant, metrics in table:
            writer.writerow((dataset, split, variant, *(metrics[key] for key in METRICS)))
        for variant in ("trained_hard", "trained_probability", "untrained_probability"):
            rows = [metrics for dataset, _, name, metrics in table if dataset == "TVSum" and name == variant]
            writer.writerow(("TVSum", "mean", variant, *(sum(row[key] for row in rows) / len(rows) for key in METRICS)))
    print(f"Results: {args.output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
