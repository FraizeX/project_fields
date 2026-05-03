# AIOps Log Analysis Assistant

So, here's the deal. If you've ever had to dig through thousands of messy log lines after a 2 AM deployment gone wrong – you know the pain. This tool was born out of that frustration.

It's a **desktop app** built in Python that takes raw system logs, chews through them with a neural network, and spits out the stuff you actually care about: what broke, when it started, and how bad it is. No cloud. No API keys. Everything stays on your machine.

> This project was built as part of a Student Independent Study (SIS) at the university. The goal wasn't to build a production-grade system – it was to really understand how anomaly detection works under the hood, from the math to the UI.

## What it actually does

In plain terms:

1. You feed it a "normal" log file – your baseline. The app parses every line, groups similar messages into templates (using a Drain-based algorithm), and turns them into numerical vectors via TF-IDF.
2. A PyTorch autoencoder trains on those vectors. It learns what "normal" looks like by compressing and reconstructing the data through a tiny bottleneck layer.
3. Then you throw a second log file at it – your target. Maybe it's from after a deploy, or from a server that's acting weird. The autoencoder tries to reconstruct each window. If it struggles – high reconstruction error – that window is flagged as anomalous.
4. The dashboard shows you everything: new templates that weren't in the baseline, frequency spikes, anomaly scores, onset timestamps.

Pretty straightforward once you see it in action.

## The six screens

The app has a sidebar with six views. Here's the quick rundown:

| View | What happens there |
|------|-------------------|
| **Login** | Create an account or sign in. Passwords are bcrypt-hashed, stored locally in SQLite. Nothing fancy, but it works. |
| **Profile** | Toggle masking on/off, set your preferred severity filter, adjust the baseline window length. These defaults stick between sessions. |
| **Upload** | Pick a `.log`, `.txt`, or `.csv` file. The parser breaks each line into timestamp, level, source, message – and you can click any line to see this breakdown visually. Educational stuff. |
| **Train** | Point it at your baseline file, set epochs and window size, hit Start. Watch the loss curve drop in real time. Takes maybe 30 seconds on a laptop for the 2k sample. |
| **Dashboard** | The main event. Choose a target file, set your threshold k, click Run. See the anomaly table, metrics (P/R/F1 if you have ground truth labels), and a summary of what changed. Export to CSV or JSON. |
| **Clusters** | Browse the templates the Drain miner discovered. Each one shows the pattern, occurrence count, and a few example lines. Useful for understanding what the parser actually extracted. |

## Requirements and setup

You'll need Python 3.10+ (I used 3.11 on Windows, but 3.12 works too). No GPU required – the model is tiny enough for any laptop CPU.

```bash
cd aiops_log_analyzer

python -m venv .venv
# on Windows:
.venv\Scripts\activate
# on Mac/Linux:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

One thing about PyTorch – the default `pip install torch` grabs the CPU build, which is exactly what we want here. If pip feels slow, check the [official selector](https://pytorch.org/get-started/locally/) and pick CPU + your Python version.

## Getting the sample data

We use the Loghub HDFS dataset (it's public): [github.com/logpai/loghub](https://github.com/logpai/loghub).

For demos, grab the `HDFS_2k.log` file from the HDFS folder and drop it into `samples/HDFS_2k.log`. That's 2000 lines – more than enough to show everything working.

If you want to see the F1 score on the dashboard, also grab `anomaly_label.csv` from the same folder and put it next to whatever file you're using as the target. The app detects it automatically and computes Precision, Recall, and F1.

The full HDFS dataset is about 1.6 GB and has ~11 million lines. You definitely don't need it for a demo, but if you want to validate the quality target (F1 ≥ 0.70), that's the one to use.

## Running it

```bash
python -m aiops
```

That's it. First launch creates the SQLite database and a few folders under `data/` automatically. Close the window to stop.

## Demo walkthrough (around 10 minutes)

This is basically the script I follow when presenting the project. Each step maps to a specific functional requirement.

| # | Do this | What it proves |
|---|---------|---------------|
| 1 | Click Sign up, make a user `student / pw1234`, then log in. | Authentication works locally. |
| 2 | Go to Profile. Toggle "Mask sensitive fields", set window = 50, save. | Profile preferences persist in the DB. |
| 3 | Open Upload, pick `samples/HDFS_2k.log`. Click a couple of lines. | Ingestion works, parser breaks lines down correctly. |
| 4 | Open Train, pick the same file, set Epochs = 30, click Start. Watch the chart. | Training pipeline runs, loss curve is visible in real time. |
| 5 | After it finishes – open Dashboard, pick a target file, click Run analysis. | Inference + baseline-vs-target comparison. |
| 6 | If `anomaly_label.csv` is present, check the P/R/F1 row. | Evaluation against ground truth. |
| 7 | Hit Export CSV, then Export JSON. | Export functionality. |
| 8 | Go to Clusters, browse the templates with examples. | Template clustering works. |
| 9 | Close the app, reopen, log back in – the run is still there in the DB. | History persistence. |

A neat trick for a more dramatic demo: take `HDFS_2k.log`, paste in 20-ish lines from a completely different log format (Apache works well), save it as `target_with_drift.log`, and use that as the target. The "New templates" and "Top spike" fields will light up immediately.

## Project layout

```
aiops_log_analyzer/
├── README.md
├── requirements.txt
├── data/                    # created at runtime – DB, models, uploads
├── samples/                 # put HDFS_2k.log and labels here
├── aiops/
│   ├── __main__.py          # entry point (python -m aiops)
│   ├── config.py            # paths, hyperparameters, regex patterns
│   ├── core/                # parsing, masking, Drain miner, TF-IDF features
│   ├── ml/                  # autoencoder model, training loop, scoring, evaluation
│   ├── db/                  # SQLAlchemy models + session factory
│   ├── services/            # auth, profile, runs orchestration, export
│   └── gui/                 # PyQt6 views and widgets
└── tests/
```

There's a layering rule I tried to stick with: `gui/` calls `services/`, `services/` calls `core/`, `ml/`, and `db/`. But `core/` and `ml/` never import from `services/` or `gui/`. That way you can test the ML pipeline in isolation – or reuse it in a Jupyter notebook later if you want.

## How the ML part works (short version)

The model is a simple undercomplete autoencoder. Four linear layers: input → 64 → 16 → 64 → output. The bottleneck is 16 neurons – way smaller than the input dimension (which is however many unique templates the Drain miner found). ReLU activations between layers, no activation on the output.

Training uses MSE loss and Adam optimizer (lr = 0.001). Each epoch, the model sees batches of TF-IDF vectors from the baseline, tries to reconstruct them, and adjusts weights based on the error.

After training, every window gets a reconstruction error score. The threshold is set at `mean + k * std` of the baseline errors (default k = 3). Anything above that – anomaly. You can slide k up or down in the dashboard to trade off precision vs recall.

Why an autoencoder and not, say, Isolation Forest? Couple of reasons. The autoencoder naturally fits the "train on normal, flag the weird" paradigm. It gives you an interpretable reconstruction error – you can see exactly how much each window deviates. And honestly, for a learning project, implementing a neural network from scratch taught me way more than calling `sklearn.IsolationForest()`.

For a longer explanation with actual formulas and code comments, check the docstrings in `aiops/ml/*.py` and `aiops/core/*.py`. I put educational notes in pretty much every module.

## Privacy

No network calls at runtime. Zero. The only time your machine talks to the internet is during `pip install` and when you download the Loghub data.

Everything – uploaded logs, trained model weights, the SQLite database – stays under `./data/`. Sensitive fields like emails, IPs, hex tokens, block IDs, and long numbers get masked before they ever reach the ML pipeline (if you enable it in Profile).

## Tests

```bash
pytest tests/
```

Covers parsing, masking, and evaluation logic. Doesn't test the GUI – that's manual for now.

## Troubleshooting

| Problem | What usually fixes it |
|---------|-----------------------|
| `ModuleNotFoundError: PyQt6` | You forgot to activate the venv before installing. |
| Nothing happens after clicking "Start training" | The file is too short for even one window. Lower the Window spinner or use a bigger file. |
| `ValueError: Target file too short` | Same thing but on the target side. |
| Training feels really slow | You're on a weak CPU. Drop Epochs to 10-15 – the loss curve still flattens enough to see convergence. |
| F1 row says "(no ground-truth labels found)" | Put `anomaly_label.csv` in the same folder as your target file. |
| `sqlite3.OperationalError: database is locked` | Another instance is running. Close it first. |

## What's next (post-MVP ideas)

Some things I'd like to add if I keep working on this:

- A proper "Run history" view that lists past analysis runs and lets you reload them.
- Replace the in-memory baseline cache with a file-backed registry so baselines survive restarts more reliably.
- More unit tests, especially for the Drain merging behavior.
- Maybe try a Variational Autoencoder – should give better calibrated anomaly scores, though the implementation is trickier.

## References

- He, P., Zhu, J., Zheng, Z., & Lyu, M. R. (2017). *Drain: An online log parsing approach with fixed depth tree.* Proceedings of ICWS.
- Zhang, Y., Zhang, H., Huang, K., Liu, S., & Yang, M. (2020). *Survey on anomaly detection technology based on logs.* Journal of Cybersecurity and Information Security, 6(6).
- Loghub dataset: https://github.com/logpai/loghub
- Klein, H. K., & Myers, M. D. (1999). *A set of principles for conducting and evaluating interpretive field studies in information systems.* MIS Quarterly, 23(1).

## License

Educational use within the SIS course. No production warranty implied.
