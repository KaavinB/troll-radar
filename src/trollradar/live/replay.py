"""Push recorded edits and reverts through the same Kafka topics as the live ingestor.

Events come from a tape the ingestor saved, or from the training history in `data/edits`. The
history knows who undid each edit and when, so a replay of it carries the full answer.
"""

import argparse
import json
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import duckdb

from trollradar.live.config import LiveConfig
from trollradar.live.ingestor import KafkaPublisher, Sink
from trollradar.live.schema import (
    KNOWN_AFTER,
    REVERTED_TAG,
    EditEvent,
    RevertEvent,
    parse_iso_epoch,
)
from trollradar.training.download import EDITS_DIR, SCHEMA

EDIT, REVERT = "edit", "revert"
MAX_PAUSE = 10.0

Timed = tuple[int, str, EditEvent | RevertEvent]


QUERY = """
with chosen as (
    select {columns} from read_parquet($files)
    where "at" >= $start and "at" < $end
    order by "at", rev_id
    {limit}
),
undoer as (
    select rev_id as undo_id, user_key as undone_by, is_cluebot as undone_by_cluebot
    from read_parquet($files)
    where is_restore
)
select 0 as kind, "at" as event_at, {columns}, null::bigint as undone_by,
    null::boolean as undone_by_cluebot
from chosen
union all
select 1, "at" + reverted_after + {known_after}, {columns}, undone_by, undone_by_cluebot
from chosen left join undoer on reverted_by = undo_id
where reverted and reverted_after is not null
order by event_at, kind, rev_id
"""


def iter_tape_events(path: Path) -> Iterator[Timed]:
    """Events from one tape file, or from every tape file in a folder by name, in written order."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    for file in files:
        with file.open(encoding="utf-8") as lines:
            for line in lines:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["kind"] == EDIT:
                    edit = EditEvent(**record["payload"])
                    yield edit.at, EDIT, edit
                elif record["kind"] == REVERT:
                    revert = RevertEvent(**record["payload"])
                    yield revert.detected_at, REVERT, revert
                else:
                    raise ValueError(f"{file}: unknown event kind {record['kind']!r}")


def _epoch(text: str | None, default: int) -> int:
    if text is None:
        return default
    if (moment := parse_iso_epoch(text)) is None:
        raise ValueError(f"expected an ISO date or time, got {text!r}")
    return moment


def _parquet_files(path: Path) -> list[str]:
    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no Parquet files in {path}")
    return [str(file) for file in files]


def _edit(row: dict) -> EditEvent:
    return EditEvent(
        rev_id=row["rev_id"],
        page_id=row["page_id"],
        page_title=f"page:{row['page_id']}",
        user_key=row["user_key"],
        at=row["at"],
        logged_out=row["logged_out"],
        edit_count=row["edit_count"],
        registered_at=row["registered_at"],
        is_bot=row["is_bot"],
        is_cluebot=row["is_cluebot"],
        has_parent=(row["page_edits"] or 1) > 1,
        parent_rev_id=None,
        rev_sha1=None,
        size=row["size"],
        diff=row["diff"],
        minor=row["minor"],
        hidden=row["hidden"],
        summary_length=row["summary_length"],
        in_section=row["in_section"],
        is_restore=row["is_restore"],
        mobile=row["mobile"],
        visual_editor=row["visual_editor"],
        filter_tag=row["filter_tag"],
        ingested_at=float(row["at"]),
    )


def _revert(row: dict) -> RevertEvent:
    return RevertEvent(
        rev_id=row["rev_id"],
        page_id=row["page_id"],
        page_title=f"page:{row['page_id']}",
        rev_at=row["at"],
        detected_at=row["event_at"],
        tags=(REVERTED_TAG,),
        undone_by_rev_id=row["reverted_by"],
        undone_by_user_key=row["undone_by"],
        undone_by_cluebot=row["undone_by_cluebot"],
        reverted_after=row["reverted_after"],
    )


def iter_parquet_events(
    parquet_path: Path,
    *,
    start: str | None = None,
    end: str | None = None,
    limit: int | None = None,
) -> Iterator[Timed]:
    """Edits saved in [start, end), first `limit` by time, each followed later by its revert.

    A revert is known `KNOWN_AFTER` seconds after the undoing edit, as in training. It is sent
    even when it falls after `end`, and even for self-reverts, which the checker must ignore.
    Who undid an edit is read from the undoing edit, which must be in the same files.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    columns = ", ".join(f'"{name}"' for name in SCHEMA.names)
    sql = QUERY.format(
        columns=columns,
        limit="" if limit is None else f"limit {int(limit)}",
        known_after=KNOWN_AFTER,
    )
    params = {
        "files": _parquet_files(parquet_path),
        "start": _epoch(start, -(2**62)),
        "end": _epoch(end, 2**62),
    }
    with duckdb.connect() as db:
        result = db.execute(sql, params)
        names = [column[0] for column in result.description]
        while rows := result.fetchmany(10_000):
            for values in rows:
                row = dict(zip(names, values, strict=True))
                if row["kind"] == 0:
                    yield row["event_at"], EDIT, _edit(row)
                else:
                    yield row["event_at"], REVERT, _revert(row)


def replay_events(
    events: Iterable[Timed],
    publisher: Sink,
    *,
    speed: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Publish events in the order given. `speed` > 0 keeps their spacing, sped up that many
    times, with no single pause over `MAX_PAUSE` seconds; 0 sends them as fast as possible.
    """
    if speed < 0:
        raise ValueError("speed must not be negative")
    started = time.monotonic()
    counts = {EDIT: 0, REVERT: 0}
    latest: int | None = None
    for event_time, kind, event in events:
        if speed > 0 and latest is not None and event_time > latest:
            sleep(min((event_time - latest) / speed, MAX_PAUSE))
        latest = event_time if latest is None else max(latest, event_time)
        if kind == EDIT:
            publisher.publish_edit(event)
        elif kind == REVERT:
            publisher.publish_revert(event)
        else:
            raise ValueError(f"unknown event kind {kind!r}")
        counts[kind] += 1
    publisher.flush()
    elapsed = time.monotonic() - started
    total = counts[EDIT] + counts[REVERT]
    return {
        "edits": counts[EDIT],
        "reverts": counts[REVERT],
        "elapsed_seconds": round(elapsed, 3),
        "events_per_second": round(total / elapsed, 1) if elapsed > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tape", type=Path, help="a tape file or folder from the ingestor")
    source.add_argument(
        "--parquet", type=Path, nargs="?", const=EDITS_DIR, help="history file or folder"
    )
    parser.add_argument("--start", help="first moment to replay, e.g. 2026-10-01 (history only)")
    parser.add_argument("--end", help="moment to stop before (history only)")
    parser.add_argument("--limit", type=int, help="most edits to replay (history only)")
    parser.add_argument("--speed", type=float, default=0.0, help="0 sends as fast as possible")
    args = parser.parse_args()
    if args.tape is not None and (args.start or args.end or args.limit is not None):
        parser.error("--start, --end and --limit only apply to --parquet")
    if args.tape is not None:
        events = iter_tape_events(args.tape)
    else:
        events = iter_parquet_events(args.parquet, start=args.start, end=args.end, limit=args.limit)
    with KafkaPublisher(LiveConfig.from_env()) as publisher:
        stats = replay_events(events, publisher, speed=args.speed)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
