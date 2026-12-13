# Web-mining pipeline: monitoring AI-generated opinion spam on X

IT4868E Web Mining capstone (Link Analysis + Opinion Mining, hybrid method/system project).

```
 daily scheduler
      │
      ▼
 crawler.py ──► ingest.py ──► scoring.py ──► snapshot.py ───────────────────► dashboard.py
 twscrape,       raw JSON →    AI detector +   graph up to day D:                Streamlit
 incremental     SQLite        sentiment for   PageRank / HITS / Louvain /
 (raw/D/*.json)  (dedup by     new comments    label propagation (L05)
                 tweet id)                     hype / defaming spam (L06)
```

| Module | Purpose |
|---|---|
| `config.py` | paths and thresholds |
| `storage.py` | SQLite schema (`data-ai-slop-detector/webmining.db`) |
| `ingest.py` | raw JSON → `tweets`, `mentions`, `text_features`; joins the existing seed scores back to real tweet ids |
| `crawler.py` | incremental X crawler (posts of the last 3 days + their replies) |
| `scoring.py` | AI-text detector + Twitter-RoBERTa sentiment for unscored comments |
| `linkanalysis.py` | interaction graph, hand-written PageRank / HITS, Louvain, betweenness, AI-score propagation |
| `opinion.py` | per-thread-owner sentiment of AI vs human comments, hype / defaming spam |
| `snapshot.py` | one daily snapshot → `daily_metrics`, `user_metrics`, `community_metrics`, `influencer_opinion` |
| `run_daily.py` | entry point (live / snapshot-only / replay) |
| `analysis.py` | experiments for the report → `data-ai-slop-detector/analysis/` |
| `annotation.py` | export 200 accounts for manual labelling, compute kappa + model quality |
| `dashboard.py` | monitoring UI |

## Setup

```bash
python -m venv venv && venv\Scripts\activate          # once
pip install -r webmining/requirements.txt
```

Needs the project data in `data_preparation/influencer_data/`, `data_preparation/outputs/processed_comments.csv`
and `data-ai-slop-detector/final_detection_processed.pkl`.

## Run (from the repo root)

```bash
python -m webmining.run_daily --replay START_DATE END_DATE      # build DB from seed, one snapshot per day
python -m webmining.analysis                                     # report experiments + figures
streamlit run webmining/dashboard.py                             # dashboard on http://localhost:8501
```

Live daily run (needs an X account for twscrape; credentials stay in the git-ignored data folder):

```bash
twscrape --db data-ai-slop-detector/twscrape_accounts.db add_cookie <name> "<cookie string>"
python -m webmining.run_daily                 # crawl -> ingest -> score -> snapshot(today)
python -m webmining.run_daily --skip-crawl    # without crawling
```

Schedule it once a day (Windows Task Scheduler, run from the repo root):

```bash
schtasks /Create /SC DAILY /ST 07:00 /TN "webmining-daily" /TR "cmd /c cd /d E:\Project_DS\ai-slop-detector && E:\Project_DS\venv\Scripts\python.exe -m webmining.run_daily"
```

Logs: `data-ai-slop-detector/logs/run_YYYYMMDD.log`; each run is also recorded in the `runs` table.

## Data and ethics

- **Labels are pseudo-labels** from the selected AI-text detector, which is not trained on short tweets; the
  0.5 threshold is a convention. Account-level claims are checked against the manual set below.
- **Seed timing:** the seed comments cover a limited observation period, so daily trends from `--replay`
  show that the system works, not how AI activity changes over time.
- **Privacy:** ordinary accounts are pseudonymised (`user_xxxxxx`) in the dashboard and in report outputs; only
  thread owners (public figures whose posts were crawled) are named. Raw data, annotation sheets and X credentials
  are git-ignored and must not be published.
- **Terms of service:** scraping X may breach its terms; crawl politely (delays are built in), only for coursework,
  and fall back to `--replay` if the account is limited.

## Manual ground truth

```bash
python -m webmining.annotation export     # annotation/accounts_to_label.csv (200 accounts, stratified)
# fill annotator_1..3 with 1 = AI/bot-like, 0 = human
python -m webmining.annotation evaluate   # Cohen's kappa, AUC/F1 of ai_mean and suspicion
```
