"""Choose a cutoff using TVSum validation videos and score the held-out videos.

Run from the CS5100_SUM_FCN_Final folder with the project venv active.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

CUTOFFS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
DEFAULT_CUTOFF = 0.50


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    project = args.project.resolve()
    runs = project / "runs"
    run_paths = [runs / f"tvsum_split_{split}" for split in range(5)]
    data = project / "data" / "eccv16_dataset_tvsum_google_pool5.h5"
    needed = [project / "sum_fcn.py", data]
    for run in run_paths:
        needed.extend((run / "config.json", run / "best.pt"))
    missing = [str(path) for path in needed if not path.is_file()]
    if missing:
        parser.error("Run from the completed project folder. Missing files:\n" + "\n".join(missing))

    import numpy as np
    import torch

    sys.path.insert(0, str(project))
    from sum_fcn import f_score, load_checkpoint, predict_summary, read_videos, summary_from_shot_values

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device("cpu")
    videos = read_videos(data, need_human=True)
    rows = []
    for split, run in enumerate(run_paths):
        config = json.loads((run / "config.json").read_text())
        validation_names, test_names = config["val_keys"], config["test_keys"]
        if not validation_names or not test_names or set(validation_names) & set(test_names):
            parser.error(f"Split {split} needs separate validation and test videos.")
        model, saved = load_checkpoint(run / "best.pt", device)
        model.eval()

        def frame_scores(names):
            return [
                (videos[name], predict_summary(model, videos[name], saved["steps"],
                                               device, "probability")[1])
                for name in names
            ]

        def mean_f1(entries, cutoff):
            scores = []
            for video, frame_score in entries:
                marked = frame_score > cutoff
                shot_values = [marked[start:end + 1].mean() for start, end in video.shots]
                summary = summary_from_shot_values(video, shot_values)
                scores.append(f_score(summary, video.human, "mean"))
            return float(np.mean(scores))

        validation = frame_scores(validation_names)
        validation_f1 = {value: mean_f1(validation, value) for value in CUTOFFS}
        cutoff = max(CUTOFFS, key=lambda value: (validation_f1[value], -abs(value - DEFAULT_CUTOFF)))
        # Test scores are computed after the validation-only choice is fixed.
        test = frame_scores(test_names)
        original, calibrated = (mean_f1(test, value) for value in (DEFAULT_CUTOFF, cutoff))
        rows.append((split, cutoff, validation_f1[cutoff], original, calibrated))
        print(f"Split {split} | chosen cutoff {cutoff:.2f} | test F1 {original:.2f}% -> {calibrated:.2f}%",
              flush=True)

    output = runs / "cutoff_validation.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "chosen_cutoff", "validation_f1", "test_f1_at_0_50", "test_f1_at_chosen_cutoff"))
        writer.writerows(rows)
    original, calibrated = np.mean([(row[3], row[4]) for row in rows], axis=0)
    print(f"Five-split average test F1: {original:.2f}% -> {calibrated:.2f}%")
    print(f"Saved {output.relative_to(project)}")


if __name__ == "__main__":
    main()
