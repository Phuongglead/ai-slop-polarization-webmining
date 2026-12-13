# Monitoring AI-generated opinion spam on X

IT4868E Web Mining capstone (Link Analysis + Opinion Mining, hybrid method/system project).

Everything in this repository belongs to the same project:

1. **Data collection and preparation** (`collect/`, `data_preparation/`): crawl influencer threads on X, clean the
   text, extract features (LSA, Empath, MiniLM), label comments with the AI-text detector and train SVM / XGBoost /
   GBM classifiers.
2. **Analysis** (`*.py`, `*.ipynb`, `EDA/`, `eda_outputs/`): EDA, hypothesis testing, clustering experiments.
3. **Web-mining pipeline** (`webmining/`): daily crawl → link analysis → opinion mining → monitoring dashboard,
   see [webmining/README.md](webmining/README.md).
4. **Dashboard** (`dashboard/`): Next.js visualisation of the labelled comments.

## Setup

```bash
CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes conda create -n slop python=3.10 -y
conda activate slop
pip install -r requirements.txt
```

To install latex-related packages (linux)

```bash
sudo apt update
sudo apt install -y texlive-latex-base texlive-latex-extra texlive-fonts-recommended texlive-fonts-extra cm-super dvipng fonts-liberation
```

## Labelling with the SOTA detector

Step 1: Select one user, filter all posts from that user with: at least 40 characters, no label.
Step 2: Select at most 20 random posts, perform SOTA detection sequentially.
Step 2.1: Fill in `ai_confidence` as a separate column.
Step 2.2: 10 posts are detected as human/ai, label all the remaining posts from the same user as human/ai.
Step 3: Select next user and perform from Step 1 to 2 again until no post left.

## Web-mining pipeline

Daily crawl → link analysis → opinion mining → dashboard: see [webmining/README.md](webmining/README.md).

## Project layout

Run all scripts from the repo root (e.g. `python data_preparation/xgb_train.py`); paths are relative to it.

```
./
├── collect/, helper/            # raw-data assembly, SOTA detector + tweetnlp helpers
├── data_preparation/            # scraping, cleaning, vectorising, labeling, SVM/XGB training
│   ├── influencer_data/         # raw tweets per influencer (*.json)          [git-ignored]
│   └── outputs/                 # processed_*, final_vectorized_*, lsa_*, empath_* CSVs [git-ignored]
├── data-ai-slop-detector/       # main datasets                               [git-ignored]
│   ├── final_detection.pkl, final_detection_processed.pkl, classifier_data_prepared.pkl
│   ├── add_dist.pkl/.csv        # final_detection + centroid distances (add_label.py)
│   ├── label_full1.csv, label_full_lsa.csv, output_file_with_label*.csv
│   └── filtered/filtered*.pkl   # ai_confidence-threshold subsets (filter.py)
├── webmining/                   # daily pipeline: crawler, link analysis, opinion mining, Streamlit dashboard
├── reports/checkpoint/          # results.json from webmining.analysis
├── models/
│   ├── svm/                     # svm_train.py / svm_train_table.py outputs
│   └── xgb/filtered1..7/, run_*/ # xgb_train.py outputs (*.joblib git-ignored)
├── EDA/, eda_outputs/           # figures/tables from eda_local.ipynb
├── dashboard/                   # Next.js dashboard
└── *.py, *.ipynb                # hypothesis testing, clustering, GBM/classifier experiments
```
