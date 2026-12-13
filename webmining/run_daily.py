"""Daily pipeline entry point.

    python -m webmining.run_daily                      # live: crawl -> ingest -> score -> snapshot(today)
    python -m webmining.run_daily --skip-crawl         # same without crawling (e.g. no X account)
    python -m webmining.run_daily --replay START_DATE END_DATE
        # replay the seed dataset day by day, as if it had been crawled daily

Schedule the live run once a day with Windows Task Scheduler (see webmining/README.md).
"""
import argparse
import sys
import time
from datetime import date, datetime, timedelta, timezone

from . import config, ingest, scoring, snapshot, storage


class Logger:
    def __init__(self):
        log_dir = config.DATA_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.f = open(log_dir / f"run_{datetime.now():%Y%m%d}.log", "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def _days(start: str, end: str):
    d, e = date.fromisoformat(start), date.fromisoformat(end)
    while d <= e:
        yield d.isoformat()
        d += timedelta(days=1)


def ensure_seed(con, log):
    if con.execute("SELECT COUNT(*) FROM tweets WHERE source = 'seed'").fetchone()[0] == 0:
        log("loading seed dataset")
        ingest.ingest_seed(con, log)
        con.commit()


def run(args, log):
    con = storage.connect()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    mode = "replay" if args.replay else ("snapshot" if args.skip_crawl else "live")
    run_id = con.execute("INSERT INTO runs (started_at, mode, status) VALUES (?, ?, 'running')",
                         (started, mode)).lastrowid
    con.commit()
    n_new, status, msg, as_of = 0, "ok", "", None
    try:
        ensure_seed(con, log)
        if args.replay:
            days = list(_days(*args.replay))
            for i, day in enumerate(days):
                snapshot.snapshot(con, day, betweenness_k=args.betweenness if i == len(days) - 1 else 0,
                                  log=log)
            as_of = days[-1]
        else:
            if not args.skip_crawl:
                from . import crawler
                try:
                    files = crawler.run(con, run_id, args.influencers, log)
                    log(f"crawl: {len(files)} files written")
                except Exception as e:
                    status, msg = "partial", f"crawl failed: {e}"
                    log(msg)
            n_new = ingest.ingest_crawled(con, log)
            con.commit()
            scoring.score_unscored(con, log=log)
            con.commit()
            as_of = args.as_of or datetime.now(timezone.utc).date().isoformat()
            snapshot.snapshot(con, as_of, betweenness_k=args.betweenness, log=log)
    except Exception as e:
        status, msg = "failed", repr(e)
        log(f"FAILED: {e!r}")
        raise
    finally:
        con.execute("UPDATE runs SET finished_at=?, as_of=?, status=?, message=?, n_new_tweets=? "
                    "WHERE run_id=?", (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                       as_of, status, msg, n_new, run_id))
        con.commit()
        con.close()
    return status


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", nargs=2, metavar=("START", "END"), help="replay seed data, YYYY-MM-DD")
    p.add_argument("--skip-crawl", action="store_true", help="ingest/score/snapshot only")
    p.add_argument("--as-of", help="snapshot date for live mode (default: today, UTC)")
    p.add_argument("--influencers", nargs="*", help="crawl only these accounts")
    p.add_argument("--betweenness", type=int, default=50, help="pivots for sampled betweenness (0=off)")
    args = p.parse_args(argv)
    log = Logger()
    t0 = time.time()
    status = run(args, log)
    log(f"done ({status}) in {time.time() - t0:.0f}s")
    return 0 if status != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
