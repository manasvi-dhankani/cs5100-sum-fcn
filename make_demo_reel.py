"""Render the held-out TVSum example using the saved split 4 checkpoint.

From the project folder, run: python make_demo_reel.py TVSum_Original.mp4
Requires the project's Python environment and FFmpeg (ffmpeg and ffprobe).
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

VIDEO_KEY = "video_12"
VIDEO_ID = "Bhxk-O1Y7Ho"
FRAME_COUNT = 13511
FRAME_RATE = Fraction(30000, 1001)
SOURCE = f"https://www.youtube.com/watch?v={VIDEO_ID}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="The original TVSum_Original.mp4")
    parser.add_argument("--output", type=Path, default=Path("demo_reel.mp4"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    run = project / "runs" / "tvsum_split_4"
    data = project / "data" / "eccv16_dataset_tvsum_google_pool5.h5"
    required = (args.original, project / "sum_fcn.py", data, run / "config.json", run / "best.pt")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Missing files:\n" + "\n".join(missing))
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        parser.error("FFmpeg and ffprobe must be on your PATH.")
    if args.output.resolve() == args.original.resolve():
        parser.error("Choose a separate output path for the reel.")

    import numpy as np
    import torch
    from sum_fcn import f_score, load_checkpoint, predict_summary, read_videos

    original = args.original.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=nb_frames,avg_frame_rate", "-of", "json", str(original)
    ]))
    streams = info["streams"]
    if (not streams or streams[0].get("nb_frames") != str(FRAME_COUNT)
            or streams[0].get("avg_frame_rate") != str(FRAME_RATE)):
        parser.error("Use TVSum_Original.mp4 for this example. Its frames must align with video_12.")

    config = json.loads((run / "config.json").read_text())
    if VIDEO_KEY not in config["test_keys"]:
        parser.error(f"{VIDEO_KEY} must be a held-out test video in split 4.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device("cpu")
    model, saved = load_checkpoint(run / "best.pt", device)
    model.eval()
    video = read_videos(data, need_human=True)[VIDEO_KEY]
    if video.n_frames != FRAME_COUNT:
        parser.error("The dataset entry does not match the frames in the original video.")
    selected, _ = predict_summary(model, video, saved["steps"], device, "probability")
    edges = np.flatnonzero(np.diff(selected.astype(np.int8), prepend=0, append=0))
    sections = list(zip(edges[0::2], edges[1::2]))
    selected_frames = int(selected.sum())
    if not sections or selected_frames > int(FRAME_COUNT * 0.15):
        parser.error("The model must select a nonempty summary within the 15% budget.")

    ffmpeg = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    with tempfile.TemporaryDirectory(prefix="sum_fcn_", dir=output.parent) as temp_dir:
        temp = Path(temp_dir)
        entries = []
        for index, (start_frame, end_frame) in enumerate(sections):
            clip = temp / f"clip_{index:03d}.mp4"
            start = float(int(start_frame) / FRAME_RATE)
            duration = float(int(end_frame - start_frame) / FRAME_RATE)
            subprocess.run(ffmpeg + [
                "-ss", f"{start:.9f}", "-i", str(original), "-t", f"{duration:.9f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", str(clip)
            ], check=True)
            entries.append(f"file '{clip.name}'")
        manifest = temp / "clips.txt"
        manifest.write_text("\n".join(entries) + "\n")
        rendered = temp / "rendered.mp4"
        subprocess.run(ffmpeg + [
            "-f", "concat", "-safe", "0", "-i", str(manifest), "-c", "copy", "-movflags", "+faststart",
            "-metadata", "title=TVSum video_12 — SUM-FCN highlight reel",
            "-metadata", f"comment=Edited from {SOURCE}, distributed by TVSum under CC BY 3.0, https://creativecommons.org/licenses/by/3.0/",
            str(rendered)
        ], check=True)
        rendered.replace(output)

    print(f"TVSum {VIDEO_KEY}, split 4, full frame scores")
    print(f"Selected {selected_frames}/{FRAME_COUNT} frames ({100*selected.mean():.2f}%)")
    print(f"F1 against human summaries: {f_score(selected, video.human, 'mean'):.2f}%")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
