"""Ask Wikipedia's own AI to score a random sample of test edits.

Stays under Wikimedia's published limit (15 calls a second without a key) and can be restarted:
edits that already have an answer are skipped.
"""

import argparse
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import duckdb
import httpx
import pandas as pd

from trollradar.features import NEW_USER_MAX_EARLIER_EDITS
from trollradar.http import client
from trollradar.training.download import EDITS_DIR, ROOT, to_epoch

MODEL = "revertrisk-multilingual"
URL = f"https://api.wikimedia.org/service/lw/inference/v1/models/{MODEL}:predict"
SCORES = ROOT / "data" / "rival_scores.parquet"
SAMPLE = 12_000
CALLS_PER_SECOND = 12
WORKERS = 16
GONE = 422  # the edit is no longer public


def sample_edits(month: str, first: str, last: str, size: int = SAMPLE) -> list[int]:
    """Random new-user edits from every page. Does not look at whether they were undone."""
    rows = duckdb.sql(f"""
        select rev_id from '{EDITS_DIR / (month + ".parquet")}'
        where not is_bot and not hidden and coalesce(page_edits, 1) > 1
          and (logged_out or coalesce(edit_count, 1) - 1 <= {NEW_USER_MAX_EARLIER_EDITS})
          and "at" >= {to_epoch(first + " 00:00:00")} and "at" < {to_epoch(last + " 00:00:00")}
        order by hash(rev_id) limit {size}
    """).fetchall()
    return [row[0] for row in rows]


class Pace:
    """Spaces calls out evenly across threads and lets the server ask for a pause."""

    def __init__(self, per_second: float):
        self.gap = 1 / per_second
        self.next = time.monotonic()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            turn = max(self.next, time.monotonic())
            self.next = turn + self.gap
        time.sleep(max(turn - time.monotonic(), 0))

    def pause(self, seconds: float) -> None:
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)


def ask(http: httpx.Client, pace: Pace, rev_id: int, seen: Counter) -> tuple | None:
    """(rev_id, risk), with a missing risk if the edit is gone. None means try again later."""
    for _ in range(6):
        pace.wait()
        try:
            reply = http.post(URL, json={"rev_id": rev_id, "lang": "en"})
        except httpx.TransportError as error:
            seen[type(error).__name__] += 1
            continue
        seen[reply.status_code] += 1
        if reply.status_code == 200:
            return rev_id, reply.json()["output"]["probabilities"]["true"]
        if reply.status_code == GONE:
            return rev_id, None
        pace.pause(float(reply.headers.get("retry-after", 10)))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2026-10")
    parser.add_argument("--first", default="2026-10-01")
    parser.add_argument("--last", default="2026-10-29", help="first day not included")
    args = parser.parse_args()

    known = pd.read_parquet(SCORES) if SCORES.exists() else pd.DataFrame(columns=["rev_id", "risk"])
    rows = list(known.itertuples(index=False, name=None))
    done = {row[0] for row in rows}
    todo = [rev for rev in sample_edits(args.month, args.first, args.last) if rev not in done]
    print(f"{len(todo):,} edits to score", flush=True)

    seen, started, pace = Counter(), time.monotonic(), Pace(CALLS_PER_SECOND)
    with client(timeout=30, connections=WORKERS) as http, ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(ask, http, pace, rev, seen) for rev in todo]
        for count, job in enumerate(as_completed(jobs), 1):
            if (answer := job.result()) is not None:
                rows.append(answer)
            if count % 500 == 0 or count == len(jobs):
                pd.DataFrame(rows, columns=["rev_id", "risk"]).to_parquet(SCORES)
                print(count, f"{time.monotonic() - started:.0f}s", dict(seen), flush=True)


if __name__ == "__main__":
    main()
