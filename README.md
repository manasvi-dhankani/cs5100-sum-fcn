# Video summarization with SUM-FCN

CS5100 research pathway project. This Python and PyTorch reimplementation tests the supervised SUM-FCN from Rochan, Ye, and Wang (ECCV 2018). A temporal CNN scores individual frames, and a knapsack optimizer selects whole shots under a 15% duration budget. F1 measures frame overlap with human summaries.

## Run the project

The commands below use Python 3.11 and CPU. An existing compatible virtual environment also works.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash download_data.sh --with-summe
```

The download script fetches PGL-SUM's precomputed GoogLeNet features, shot boundaries, and split files for TVSum and SumMe. Allow about 250 MB for the archives and extracted data. On Linux, use `bsdtar` or install `libarchive-c` in the environment when the system libarchive is available.

| Command | Experiment |
|---|---|
| `python run_project.py --quick --output runs_quick` | One TVSum split and the SumMe transfer check |
| `python run_project.py` | Five TVSum splits and one TVSum-to-SumMe transfer test, saved in `runs/` |
| `python calibrate_cutoff.py` | Uses the checkpoints in `runs/`. Chooses cutoffs on validation videos and scores held-out videos. |
| `python run_extra.py` | Trains and tests within each dataset with five splits and three seeds, saved in `runs_extra/` |

The runners save checkpoints, training logs, per-video scores, and summary tables. Exact F1 values can vary by PyTorch version and system. To render the example reel, download the matching TVSum source video ([Bhxk-O1Y7Ho](https://www.youtube.com/watch?v=Bhxk-O1Y7Ho), available in the [TVSum dataset](https://github.com/yalesong/tvsum)) and run `python make_demo_reel.py ORIGINAL.mp4` after the full `run_project.py` run. The script needs `ffmpeg` and `ffprobe` on the PATH.

## Results

These are the Mac runs, averaged across five splits within each of three seeds. The ± values are standard deviations across those seed averages. Changing the seed also changes the validation partition. TVSum averages F1 over annotators, and SumMe uses the best matching annotation for each video.

| Dataset | Paper's supervised F1 | Fixed 0.50 cutoff | Full frame scores | Equal shot scores | Untrained model, full scores |
|---|---:|---:|---:|---:|---:|
| TVSum | 56.8% | 42.44% ± 13.40 | 58.10% ± 1.93 | 58.87% | 59.41% |
| SumMe | 47.5% | 34.70% ± 5.82 | 45.84% ± 1.20 | 45.79% | 45.13% |

In a separate TVSum run with seed 5100, a cutoff chosen on validation videos increased held-out F1 from 26.05% to 46.84%. Using the full frame scores with the same checkpoints reached 55.41%. The TVSum checkpoint evaluated on SumMe reached 42.61% with full frame scores. The paper's SumMe transfer setup used additional training datasets.

Continuous scores improved F1 and made it more stable across seeds. The controls show that the selection algorithm can produce strong overlap without learning. The reproduction uses a smaller model, approximated training labels, and the PGL-SUM splits, so the paper's results are benchmarks for context.

See [all runs](results/multi_seed_runs.csv), the [three-seed summary](results/multi_seed_summary.csv), the [single-seed summary](results/single_seed_summary.csv), and the [cutoff experiment](results/cutoff_validation.csv).

## References and AI assistance

- Rochan, Ye, and Wang. [Video Summarization Using Fully Convolutional Sequence Networks](https://arxiv.org/abs/1805.10538). ECCV 2018.
- [PGL-SUM feature datasets and split files](https://github.com/e-apostolidis/PGL-SUM/tree/master/data).

