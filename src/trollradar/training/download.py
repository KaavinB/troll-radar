"""Download monthly Wikipedia edit history and keep only the columns we need.

The raw files hold usernames and edit summaries. Neither is written to disk: users become a
one-way hash and summaries become a length.

Some raw columns describe today instead of the moment of the edit, such as whether the page is a
redirect. Those are not kept, because a model trained on them would be seeing the future.
"""

import argparse
import calendar
import hashlib
import subprocess
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from trollradar.http import user_agent

ROOT = Path(__file__).resolve().parents[3]
EDITS_DIR = ROOT / "data" / "edits"
SNAPSHOT = "2026-11"
URL = (
    "https://dumps.wikimedia.org/other/mediawiki_history/"
    "{snapshot}/enwiki/{snapshot}.enwiki.{month}.tsv.bz2"
)
MAX_CONNECTIONS = 3  # Wikimedia's published cap per address
BATCH = 400_000
MIN_EDITS_PER_MONTH = 2_500_000

# Positions in the 78-column file, counted from zero.
ENTITY, EVENT, AT, COMMENT, USER_ID, USER_TEXT = 2, 3, 4, 5, 6, 9
BOT, ANONYMOUS, TEMPORARY, IMPORTED, REGISTERED, EDIT_COUNT = 14, 19, 20, 22, 23, 26
PAGE_ID, NAMESPACE, PAGE_CREATED, PAGE_EDITS = 28, 31, 37, 39
REV_ID, MINOR, HIDDEN_PARTS, SIZE, DIFF = 60, 62, 63, 65, 66
REVERTED, REVERTED_BY, REVERTED_AFTER, IS_RESTORE, TAGS = 72, 73, 74, 75, 77
COLUMNS = 78

FILTER_WORDS = ("possible", "blanking", "repeating", "removed", "replaced", "shouting")

SCHEMA = pa.schema(
    [
        ("rev_id", pa.int64()),
        ("at", pa.int64()),
        ("page_id", pa.int64()),
        ("user_key", pa.int64()),
        ("logged_out", pa.bool_()),
        ("edit_count", pa.int32()),
        ("registered_at", pa.int64()),
        ("is_bot", pa.bool_()),
        ("is_cluebot", pa.bool_()),
        ("page_created_at", pa.int64()),
        ("page_edits", pa.int32()),
        ("size", pa.int32()),
        ("diff", pa.int32()),
        ("minor", pa.bool_()),
        ("hidden", pa.bool_()),
        ("summary_length", pa.int32()),
        ("in_section", pa.bool_()),
        ("is_restore", pa.bool_()),
        ("mobile", pa.bool_()),
        ("visual_editor", pa.bool_()),
        ("filter_tag", pa.bool_()),
        ("reverted", pa.bool_()),
        ("reverted_by", pa.int64()),
        ("reverted_after", pa.int64()),
    ]
)


@lru_cache(maxsize=20_000)
def _day_start(day: str) -> int:
    return calendar.timegm((int(day[:4]), int(day[5:7]), int(day[8:10]), 0, 0, 0))


def to_epoch(text: str) -> int | None:
    """'2026-11-01 00:00:09.0' (always UTC) as whole seconds since 1970."""
    if not text:
        return None
    clock = int(text[11:13]) * 3600 + int(text[14:16]) * 60 + int(text[17:19])
    return _day_start(text[:10]) + clock


def user_key(user_id: str, user_text: str) -> int | None:
    """A stable number for a user that cannot be turned back into a name or address.

    None when an administrator later hid who made the edit.
    """
    if not user_id and not user_text:
        return None
    digest = hashlib.blake2b((user_id or user_text).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def summary_shape(comment: str) -> tuple[int, bool]:
    """Length of the summary the user typed, and whether they edited one section.

    Wikipedia adds '/* Section name */' by itself, so that part is not counted.
    """
    if comment.startswith("/*") and "*/" in comment:
        return len(comment.split("*/", 1)[1].strip()), True
    return len(comment.strip()), False


def _number(text: str) -> int | None:
    return int(text) if text else None


def parse(line: str) -> tuple | None:
    """One article edit as a row matching SCHEMA, or None for anything else."""
    f = line.rstrip("\n").split("\t")
    if len(f) != COLUMNS or f[ENTITY] != "revision" or f[EVENT] != "create":
        return None
    if f[NAMESPACE] != "0" or not f[PAGE_ID] or f[IMPORTED] == "true":
        return None
    length, in_section = summary_shape(f[COMMENT])
    tags = f[TAGS].lower()
    return (
        int(f[REV_ID]),
        to_epoch(f[AT]),
        int(f[PAGE_ID]),
        user_key(f[USER_ID], f[USER_TEXT]),
        f[ANONYMOUS] == "true" or f[TEMPORARY] == "true",
        _number(f[EDIT_COUNT]),
        to_epoch(f[REGISTERED]),
        f[BOT] != "",
        f[USER_TEXT] == "ClueBot NG",
        to_epoch(f[PAGE_CREATED]),
        _number(f[PAGE_EDITS]),
        _number(f[SIZE]),
        _number(f[DIFF]),
        f[MINOR] == "true",
        f[HIDDEN_PARTS] != "",
        length,
        in_section,
        f[IS_RESTORE] == "true",
        "mobile" in tags,
        "visualeditor" in tags,
        any(word in tags for word in FILTER_WORDS),
        f[REVERTED] == "true",
        _number(f[REVERTED_BY]),
        _number(f[REVERTED_AFTER]),
    )


def batches(lines: Iterable[str], size: int = BATCH) -> Iterator[pa.Table]:
    rows: list[tuple] = []
    for line in lines:
        if (row := parse(line)) is not None:
            rows.append(row)
        if len(rows) >= size:
            yield _table(rows)
            rows = []
    if rows:
        yield _table(rows)


def _table(rows: list[tuple]) -> pa.Table:
    columns = [
        pa.array(column, type=field.type)
        for column, field in zip(zip(*rows, strict=True), SCHEMA, strict=True)
    ]
    return pa.Table.from_arrays(columns, schema=SCHEMA)


def fetch_month(month: str) -> str:
    """Stream one month to Parquet. A cut-off download raises instead of leaving a short file.

    A finished month is skipped, unless it was saved before the columns changed.
    """
    target = EDITS_DIR / f"{month}.parquet"
    if target.exists() and pq.read_schema(target).names == SCHEMA.names:
        return f"{month} already here"
    partial = target.with_suffix(".partial")
    url = URL.format(snapshot=SNAPSHOT, month=month)
    fetch = subprocess.Popen(
        ["curl", "-sSf", "--retry", "3", "-A", user_agent(), url], stdout=subprocess.PIPE
    )
    unpack = subprocess.Popen(["bzip2", "-dc"], stdin=fetch.stdout, stdout=subprocess.PIPE)
    fetch.stdout.close()
    rows = 0
    with pq.ParquetWriter(partial, SCHEMA, compression="zstd") as writer:
        for table in batches(raw.decode("utf-8", "replace") for raw in unpack.stdout):
            writer.write_table(table)
            rows += table.num_rows
    if fetch.wait() or unpack.wait() or rows < MIN_EDITS_PER_MONTH:
        partial.unlink()
        raise RuntimeError(f"{month}: download was cut short after {rows:,} edits")
    partial.rename(target)
    return f"{month} {rows:,} article edits"


def months(first: str, last: str) -> list[str]:
    year, month = map(int, first.split("-"))
    found = []
    while (name := f"{year}-{month:02d}") <= last:
        found.append(name)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default="2025-08")
    parser.add_argument("--last", default="2026-10")
    args = parser.parse_args()
    EDITS_DIR.mkdir(parents=True, exist_ok=True)
    newest_first = reversed(months(args.first, args.last))
    with ProcessPoolExecutor(MAX_CONNECTIONS) as pool:
        for message in pool.map(fetch_month, newest_first):
            print(message, flush=True)


if __name__ == "__main__":
    main()
