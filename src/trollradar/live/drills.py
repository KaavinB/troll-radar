"""Reliability drills for the live pipeline, run against the Docker services.

The crash drill replays the same edits twice, each time into fresh topics, a fresh PostgreSQL
schema and a spare Redis database. The first run is clean. In the second, the checker and then
the scorer are killed with SIGKILL partway through and restarted under the same consumer group,
so Redpanda hands the replacement everything after the last committed offset. Both runs must end
with the same predictions and the same junk outcomes, none lost and none stored twice.

The replay drill pushes one full day of history through the pipeline as fast as it will go and
measures each stage. The stages run one after another, so the end-to-end time is their sum.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import redis
from confluent_kafka import Consumer, KafkaError, KafkaException, TopicPartition
from confluent_kafka.admin import AdminClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from trollradar.facts import record
from trollradar.live.checker import run_checker
from trollradar.live.config import LiveConfig
from trollradar.live.ingestor import KafkaPublisher
from trollradar.live.replay import iter_parquet_events, replay_events
from trollradar.live.scorer import run_scorer
from trollradar.live.store import PostgresStore
from trollradar.training.download import EDITS_DIR

COMMAND = "uv run python -m trollradar.live.drills"
DEFAULT_PARQUET = EDITS_DIR / "2026-10.parquet"
DEFAULT_DAY = "2026-10-01"
DEFAULT_CRASH_EDITS = 4000
DAY_SECONDS = 86400.0
KILL_SHARE = 0.25
COUNT_POLL_SECONDS = 0.01
LAG_POLL_SECONDS = 0.1
# A SIGKILLed consumer keeps its partition until the broker drops it (45 s by default), so a
# replacement can sit idle that long before it catches up.
CATCH_UP_TIMEOUT = 300.0
REACH_TIMEOUT = 120.0
# Every child process stops on its own after this long, even if the drill dies first.
ORPHAN_GUARD_SECONDS = 1800.0
CLEAN_RUN_CAP_SECONDS = 7200.0
CHECKER_FLAGS = ("--no-rival", "--no-api-fallback", "--metrics-port", "0")
SCORER_FLAGS = ("--no-pageviews", "--no-parent-sizes", "--metrics-port", "0")


def next_day(day: str) -> str:
    """The ISO date after `day`, e.g. 2026-10-31 -> 2026-11-01."""
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def verify_recovery(
    baseline_predictions: dict[int, float],
    crash_predictions: dict[int, float],
    total_rows: int,
    baseline_outcomes: dict[int, bool],
    crash_outcomes: dict[int, bool],
) -> dict:
    """Compare the crash run with the clean run. Raises AssertionError on any difference.

    Risks are not compared: the scorer reads edits and undone events from two topics, and the
    order it sees them in differs between any two runs, crash or not.
    """
    lost = set(baseline_predictions) - set(crash_predictions)
    extra = set(crash_predictions) - set(baseline_predictions)
    mismatched = {
        rev_id
        for rev_id in set(baseline_outcomes) | set(crash_outcomes)
        if baseline_outcomes.get(rev_id) != crash_outcomes.get(rev_id)
    }
    result = {
        "lost_predictions": len(lost),
        "extra_predictions": len(extra),
        "duplicate_predictions": total_rows - len(crash_predictions),
        "outcome_mismatches": len(mismatched),
    }
    if any(result.values()):
        examples = {
            "lost": sorted(lost)[:5],
            "extra": sorted(extra)[:5],
            "outcome_mismatches": [
                (rev_id, baseline_outcomes.get(rev_id), crash_outcomes.get(rev_id))
                for rev_id in sorted(mismatched)[:5]
            ],
        }
        raise AssertionError(f"crash run differs from the clean run: {result}; e.g. {examples}")
    return result


def _rate(count: int, seconds: float) -> float | None:
    return round(count / seconds, 1) if seconds > 0 else None


def throughput_metrics(
    edits: int,
    reverts: int,
    producer_s: float,
    checker_s: float,
    scorer_s: float,
    window_seconds: float = DAY_SECONDS,
) -> dict:
    """Events per second for each stage, run one after another. A rate is None when its stage
    took no measurable time. The scorer reads only edits from the replay, so its rate counts
    edits; the producer and checker handle edits and reverts."""
    events = edits + reverts
    end_to_end = producer_s + checker_s + scorer_s
    return {
        "producer_events_per_sec": _rate(events, producer_s),
        "checker_events_per_sec": _rate(events, checker_s),
        "scorer_edits_per_sec": _rate(edits, scorer_s),
        "end_to_end_seconds": round(end_to_end, 3),
        "realtime_speedup": round(window_seconds / end_to_end, 1) if end_to_end > 0 else None,
    }


def _redis_db_url(redis_url: str, db: int) -> str:
    return urlunsplit(urlsplit(redis_url)._replace(path=f"/{db}"))


def _redis_db(redis_url: str) -> int:
    path = urlsplit(redis_url).path.strip("/")
    return int(path) if path else 0


def _delete_topics(brokers: str, topics: tuple[str, ...]) -> None:
    admin = AdminClient({"bootstrap.servers": brokers})
    futures = admin.delete_topics(list(topics), operation_timeout=30)
    for future in futures.values():
        try:
            future.result()
        except KafkaException as error:
            if error.args[0].code() != KafkaError.UNKNOWN_TOPIC_OR_PART:
                raise


@contextmanager
def _isolated_env(base_config: LiveConfig, redis_db: int = 2) -> Iterator[LiveConfig]:
    """Fresh topics, a fresh PostgreSQL schema and an emptied spare Redis database, all removed
    afterwards. The live topics, schema and Redis database are never touched."""
    if redis_db == _redis_db(base_config.redis_url):
        raise ValueError(f"redis database {redis_db} holds live state; pick a spare one")
    tag = uuid.uuid4().hex[:12]
    schema = f"drill_{tag}"
    config = replace(
        base_config,
        edits_topic=f"drill.edits.{tag}",
        reverts_topic=f"drill.reverts.{tag}",
        undone_topic=f"drill.undone.{tag}",
        redis_url=_redis_db_url(base_config.redis_url, redis_db),
        postgres_dsn=make_conninfo(base_config.postgres_dsn, options=f"-c search_path={schema}"),
        tape_dir=None,
    )
    topics = (config.edits_topic, config.reverts_topic, config.undone_topic)
    with (
        psycopg.connect(base_config.postgres_dsn, autocommit=True) as admin,
        redis.Redis.from_url(config.redis_url) as spare,
    ):
        try:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            spare.flushdb()
            with PostgresStore(config.postgres_dsn) as store:
                store.ensure_schema()
            yield config
        finally:
            admin.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
            )
            spare.flushdb()
            _delete_topics(config.kafka_brokers, topics)


def _count(db: psycopg.Connection, table: str) -> int:
    query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))
    return db.execute(query).fetchone()[0]


def _read_results(db: psycopg.Connection) -> dict:
    return {
        "predictions": dict(db.execute("SELECT rev_id, risk FROM predictions").fetchall()),
        "prediction_rows": _count(db, "predictions"),
        "outcomes": dict(db.execute("SELECT rev_id, junk FROM outcomes").fetchall()),
    }


def _replay(config: LiveConfig, parquet_path: Path, start: str, end: str | None, limit: int | None):
    events = iter_parquet_events(parquet_path, start=start, end=end, limit=limit)
    with KafkaPublisher(config) as publisher:
        return replay_events(events, publisher)


def _run_clean(config: LiveConfig, sent: dict) -> dict:
    """Run the checker, then the scorer, in this process until each has read every event."""
    events = sent["edits"] + sent["reverts"]
    started = time.monotonic()
    checker = run_checker(
        config,
        group_id=f"{config.edits_topic}.checker",
        max_messages=events,
        max_seconds=CLEAN_RUN_CAP_SECONDS,
        use_rival=False,
        use_api_fallback=False,
    )
    checker_s = time.monotonic() - started
    if checker["edits_indexed"] + checker["reverts_seen"] < events:
        raise TimeoutError(f"checker read only part of {events} events: {checker}")
    started = time.monotonic()
    scorer = run_scorer(
        config,
        group_id=f"{config.edits_topic}.scorer",
        max_messages=sent["edits"] + checker["undone_emitted"],
        max_seconds=CLEAN_RUN_CAP_SECONDS,
        use_pageviews=False,
        use_parent_sizes=False,
    )
    scorer_s = time.monotonic() - started
    if scorer["edits_seen"] < sent["edits"]:
        raise TimeoutError(f"scorer read only part of {sent['edits']} edits: {scorer}")
    return {"checker": checker, "scorer": scorer, "checker_s": checker_s, "scorer_s": scorer_s}


def _child_env(config: LiveConfig) -> dict[str, str]:
    return os.environ | {
        "TROLLRADAR_KAFKA_BROKERS": config.kafka_brokers,
        "TROLLRADAR_EDITS_TOPIC": config.edits_topic,
        "TROLLRADAR_REVERTS_TOPIC": config.reverts_topic,
        "TROLLRADAR_UNDONE_TOPIC": config.undone_topic,
        "TROLLRADAR_REDIS_URL": config.redis_url,
        "TROLLRADAR_POSTGRES_DSN": config.postgres_dsn,
        "TROLLRADAR_MODEL_PATH": str(config.model_path),
        "TROLLRADAR_FLAG_CUTOFF": str(config.flag_cutoff),
        "TROLLRADAR_ENABLE_PAGEVIEWS": "false",
        "TROLLRADAR_ENABLE_RIVAL": "false",
    }


class _Stage:
    """One pipeline stage run as child processes, so it can be killed like a real service."""

    def __init__(
        self,
        config: LiveConfig,
        stack: ExitStack,
        log_dir: Path,
        name: str,
        topics: tuple[str, str],
        flags: tuple[str, ...],
    ):
        self.name = name
        self._group_id = f"{config.edits_topic}.{name}"
        self._command = [
            sys.executable,
            "-m",
            f"trollradar.live.{name}",
            "--group-id",
            self._group_id,
            "--max-seconds",
            str(ORPHAN_GUARD_SECONDS),
            *flags,
        ]
        self._env = _child_env(config)
        self._log_dir = log_dir
        self._starts = 0
        self._log: Path | None = None
        self.proc: subprocess.Popen | None = None
        # Never subscribes, so it reads the group's committed offsets without joining it.
        self._lag = Consumer(
            {
                "bootstrap.servers": config.kafka_brokers,
                "group.id": self._group_id,
                "enable.auto.commit": False,
            }
        )
        stack.callback(self._lag.close)
        self._partitions = [
            TopicPartition(topic, partition)
            for topic in topics
            for partition in self._lag.list_topics(topic, timeout=10).topics[topic].partitions
        ]
        stack.callback(self._stop_quietly)

    def start(self) -> None:
        self._starts += 1
        log = self._log_dir / f"{self.name}-{self._starts}.log"
        with log.open("wb") as output:
            self.proc = subprocess.Popen(
                self._command, env=self._env, stdout=output, stderr=subprocess.STDOUT
            )
        self._log = log

    def kill(self) -> float:
        """SIGKILL the running process. Returns the moment it was sent."""
        os.kill(self.proc.pid, signal.SIGKILL)
        killed_at = time.monotonic()
        self.proc.wait()
        return killed_at

    def stop(self) -> None:
        """SIGTERM, which the consumer loop treats as a clean stop."""
        self.proc.send_signal(signal.SIGTERM)
        if (code := self.proc.wait(timeout=60)) != 0:
            raise RuntimeError(f"{self.name} exited with {code} on SIGTERM:\n{self._tail()}")

    def lag(self) -> int:
        """Messages in its topics that this stage's consumer group has not committed yet."""
        lag = 0
        for committed in self._lag.committed(self._partitions, timeout=10):
            low, high = self._lag.get_watermark_offsets(committed, timeout=10, cached=False)
            lag += high - max(committed.offset, low)
        return lag

    def wait_for(self, condition: Callable[[], bool], what: str, timeout: float, every: float):
        deadline = time.monotonic() + timeout
        while not condition():
            if (code := self.proc.poll()) is not None:
                raise RuntimeError(f"{self.name} exited with {code} before {what}:\n{self._tail()}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.name}: no {what} within {timeout:.0f}s:\n{self._tail()}")
            time.sleep(every)

    def _tail(self, lines: int = 20) -> str:
        return "\n".join(self._log.read_text(errors="replace").splitlines()[-lines:])

    def _stop_quietly(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def _crash_and_recover(stage: _Stage, db: psycopg.Connection, table: str, kill_at: int, total: int):
    """Start the stage, SIGKILL it once `table` holds `kill_at` rows, restart it under the same
    consumer group and wait until it has committed every message. Returns (rows at the kill,
    seconds from the kill until the replacement caught up)."""
    stage.start()
    stage.wait_for(
        lambda: _count(db, table) >= kill_at,
        f"{kill_at} rows in {table}",
        REACH_TIMEOUT,
        COUNT_POLL_SECONDS,
    )
    killed_at = stage.kill()
    rows_at_kill = _count(db, table)
    if not 0 < rows_at_kill < total:
        raise AssertionError(
            f"{stage.name} was killed with {rows_at_kill} of {total} rows in {table}, not "
            "partway through; replay more edits"
        )
    stage.start()
    stage.wait_for(lambda: stage.lag() == 0, "catch-up", CATCH_UP_TIMEOUT, LAG_POLL_SECONDS)
    recovery = time.monotonic() - killed_at
    stage.stop()
    return rows_at_kill, round(recovery, 2)


def run_crash_drill(
    base_config: LiveConfig, parquet_path: Path, day: str, limit: int = DEFAULT_CRASH_EDITS
) -> dict:
    """Kill the checker and then the scorer mid-run and check nothing was lost or doubled."""
    with _isolated_env(base_config) as config:
        sent = _replay(config, parquet_path, day, None, limit)
        _run_clean(config, sent)
        with psycopg.connect(config.postgres_dsn, autocommit=True) as db:
            baseline = _read_results(db)
    edits = sent["edits"]
    expected_predictions = len(baseline["predictions"])
    if expected_predictions == 0:
        raise AssertionError(f"the clean run of {edits} edits stored no predictions")

    with (
        _isolated_env(base_config) as config,
        psycopg.connect(config.postgres_dsn, autocommit=True) as db,
        ExitStack() as stack,
    ):
        again = _replay(config, parquet_path, day, None, limit)
        if (again["edits"], again["reverts"]) != (edits, sent["reverts"]):
            raise AssertionError(f"the crash run replayed {again}, the clean run {sent}")
        log_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="drill-")))
        checker = _Stage(
            config,
            stack,
            log_dir,
            "checker",
            (config.edits_topic, config.reverts_topic),
            CHECKER_FLAGS,
        )
        checker_killed_at, checker_recovery = _crash_and_recover(
            checker, db, "seen_revisions", max(1, int(edits * KILL_SHARE)), edits
        )
        scorer = _Stage(
            config,
            stack,
            log_dir,
            "scorer",
            (config.edits_topic, config.undone_topic),
            SCORER_FLAGS,
        )
        scorer_killed_at, scorer_recovery = _crash_and_recover(
            scorer,
            db,
            "predictions",
            max(1, int(expected_predictions * KILL_SHARE)),
            expected_predictions,
        )
        crashed = _read_results(db)

    checks = verify_recovery(
        baseline["predictions"],
        crashed["predictions"],
        crashed["prediction_rows"],
        baseline["outcomes"],
        crashed["outcomes"],
    )
    return {
        "crash_edits": edits,
        "baseline_predictions": expected_predictions,
        "baseline_outcomes": len(baseline["outcomes"]),
        "checker_killed_at": checker_killed_at,
        "checker_recovery_seconds": checker_recovery,
        "scorer_killed_at": scorer_killed_at,
        "scorer_recovery_seconds": scorer_recovery,
        "lost_predictions": checks["lost_predictions"],
        "duplicate_predictions": checks["duplicate_predictions"],
        "outcome_mismatches": checks["outcome_mismatches"],
    }


def run_replay_drill(base_config: LiveConfig, parquet_path: Path, day: str) -> dict:
    """Replay the 24 hours from `day` as fast as possible and time each stage."""
    with _isolated_env(base_config) as config:
        sent = _replay(config, parquet_path, day, next_day(day), None)
        if sent["edits"] == 0:
            raise AssertionError(f"no edits on {day} in {parquet_path}")
        clean = _run_clean(config, sent)
        with psycopg.connect(config.postgres_dsn, autocommit=True) as db:
            rows, distinct = db.execute(
                "SELECT count(*), count(DISTINCT rev_id) FROM predictions"
            ).fetchone()
            junk = db.execute("SELECT count(*) FROM outcomes WHERE junk").fetchone()[0]
    if rows != distinct:
        raise AssertionError(f"{rows - distinct} revisions have more than one prediction row")
    return {
        "day": day,
        "edits": sent["edits"],
        "reverts": sent["reverts"],
        "predictions": rows,
        "junk_outcomes": junk,
        "producer_seconds": sent["elapsed_seconds"],
        "checker_seconds": round(clean["checker_s"], 3),
        "scorer_seconds": round(clean["scorer_s"], 3),
    } | throughput_metrics(
        sent["edits"],
        sent["reverts"],
        sent["elapsed_seconds"],
        clean["checker_s"],
        clean["scorer_s"],
    )


def _facts(crash: dict | None, replay: dict | None) -> list[tuple[str, object]]:
    facts: list[tuple[str, object]] = []
    if crash is not None:
        facts += [
            ("Crash drill: edits replayed", crash["crash_edits"]),
            ("Crash drill: predictions in the clean run", crash["baseline_predictions"]),
            ("Crash drill: outcomes in the clean run", crash["baseline_outcomes"]),
            ("Crash drill: edits indexed when the checker got SIGKILL", crash["checker_killed_at"]),
            (
                "Crash drill: seconds from checker SIGKILL to caught up",
                crash["checker_recovery_seconds"],
            ),
            (
                "Crash drill: predictions stored when the scorer got SIGKILL",
                crash["scorer_killed_at"],
            ),
            (
                "Crash drill: seconds from scorer SIGKILL to caught up",
                crash["scorer_recovery_seconds"],
            ),
            ("Crash drill: predictions lost", crash["lost_predictions"]),
            ("Crash drill: predictions stored twice", crash["duplicate_predictions"]),
            ("Crash drill: outcomes that differ from the clean run", crash["outcome_mismatches"]),
        ]
    if replay is not None:
        facts += [
            ("Replay drill: day replayed (UTC)", replay["day"]),
            ("Replay drill: edits", replay["edits"]),
            ("Replay drill: reverts", replay["reverts"]),
            ("Replay drill: predictions stored", replay["predictions"]),
            ("Replay drill: junk outcomes stored", replay["junk_outcomes"]),
            ("Replay drill: producer seconds", replay["producer_seconds"]),
            ("Replay drill: checker seconds", replay["checker_seconds"]),
            ("Replay drill: scorer seconds", replay["scorer_seconds"]),
            ("Replay drill: producer events per second", replay["producer_events_per_sec"]),
            ("Replay drill: checker events per second", replay["checker_events_per_sec"]),
            ("Replay drill: scorer edits per second", replay["scorer_edits_per_sec"]),
            ("Replay drill: end-to-end seconds (stages in turn)", replay["end_to_end_seconds"]),
            ("Replay drill: times faster than real time", replay["realtime_speedup"]),
        ]
    return facts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET, help="history file")
    parser.add_argument("--day", default=DEFAULT_DAY, help="UTC day to replay, e.g. 2026-10-01")
    parser.add_argument(
        "--crash-edits",
        type=int,
        default=DEFAULT_CRASH_EDITS,
        help="edits in the crash drill; enough that a kill lands mid-run",
    )
    parser.add_argument("--skip-crash", action="store_true")
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument(
        "--no-record", action="store_true", help="do not write facts/m3-drills.json"
    )
    args = parser.parse_args()
    if args.skip_crash and args.skip_replay:
        parser.error("--skip-crash and --skip-replay together leave nothing to run")
    if args.crash_edits < 1:
        parser.error("--crash-edits must be at least 1")
    if not args.parquet.exists():
        parser.error(f"{args.parquet} does not exist")
    try:
        next_day(args.day)
    except ValueError:
        parser.error(f"--day must be an ISO date like 2026-10-01, got {args.day!r}")

    config = LiveConfig.from_env()
    crash = (
        None
        if args.skip_crash
        else run_crash_drill(config, args.parquet, args.day, args.crash_edits)
    )
    replay = None if args.skip_replay else run_replay_drill(config, args.parquet, args.day)
    print(json.dumps({"crash": crash, "replay": replay}, indent=2))
    if args.no_record:
        return
    command = " ".join([COMMAND, *map(shlex.quote, sys.argv[1:])])
    print(f"wrote {record('m3-drills', command, _facts(crash, replay))}")


if __name__ == "__main__":
    main()
