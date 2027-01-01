"""Where the live scorer keeps its state.

Redis holds what scoring needs within milliseconds: page and user memory, markers that make each
event count once, and short-lived caches. PostgreSQL holds the lasting record: predictions, what
happened to each edit, and the rival model's scores. Each has an in-memory twin for tests; the
twins ignore expiry times.
"""

import copy
import json
import math
import statistics
from dataclasses import asdict, fields
from typing import Protocol, Self

import psycopg
import redis
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from trollradar.facts import ROOT
from trollradar.live.records import OutcomeRecord, PredictionRecord, RivalRecord
from trollradar.memory import (
    DAY,
    HOUR,
    MAX_STORED_COUNT,
    PAGE_COUNTS,
    USER_COUNTS,
    PageMemory,
    UserMemory,
    _amounts,
)

SCHEMA_SQL = ROOT / "sql" / "schema.sql"

APPLIED_TTL = int(7 * DAY)
MEMORY_TTL = int(180 * DAY)
CACHE_TTL = int(DAY)
PAGE_REVISIONS_TTL = int(72 * HOUR)
RECENT_REVISIONS = 30
SETTLE_HORIZON = 48 * 3600

PAGE_HALF_LIVES = tuple(half_life for _, half_life in PAGE_COUNTS)
USER_HALF_LIVES = tuple(half_life for _, half_life in USER_COUNTS)


class _Closing:
    def close(self) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class StateStore(Protocol):
    def is_edit_applied(self, rev_id: int) -> bool: ...

    def is_undo_applied(self, rev_id: int) -> bool: ...

    def get_page_memory(self, page_id: int) -> PageMemory: ...

    def get_user_memory(self, user_key: int) -> UserMemory: ...

    def record_edit_memory(
        self, rev_id: int, page_id: int, user_key: int | None, at: float, is_new: bool
    ) -> bool:
        """Apply an edit to memory once. False if this revision was already applied."""
        ...

    def record_undone_memory(
        self, rev_id: int, page_id: int, user_key: int, at: float, seconds_up: float
    ) -> bool:
        """Apply the undoing of revision `rev_id` once. False if it was already applied."""
        ...

    def cache_rev_size(self, rev_id: int, size: int) -> None: ...

    def get_rev_size(self, rev_id: int) -> int | None: ...

    def cache_pageviews(self, page_title: str, daily_views: float | None) -> None: ...

    def get_pageviews(self, page_title: str) -> tuple[bool, float | None]:
        """(False, None) when nothing is cached; (True, None) when "no views known" is cached."""
        ...

    def record_page_revision(self, page_id: int, rev: dict) -> None:
        """`rev` must hold "rev_id"; a page keeps its 30 highest revision ids."""
        ...

    def get_recent_page_revisions(self, page_id: int, limit: int = 30) -> list[dict]: ...

    def save_pending_revert(self, rev_id: int, payload_json: str) -> None: ...

    def get_pending_revert(self, rev_id: int) -> str | None: ...

    def delete_pending_revert(self, rev_id: int) -> None: ...

    def close(self) -> None: ...


class InMemoryStateStore(_Closing):
    def __init__(self):
        self._applied_edits: set[int] = set()
        self._applied_undos: set[int] = set()
        self._pages: dict[int, PageMemory] = {}
        self._users: dict[int, UserMemory] = {}
        self._rev_sizes: dict[int, int] = {}
        self._pageviews: dict[str, float | None] = {}
        self._page_revisions: dict[int, dict[int, dict]] = {}
        self._pending_reverts: dict[int, str] = {}

    def is_edit_applied(self, rev_id: int) -> bool:
        return rev_id in self._applied_edits

    def is_undo_applied(self, rev_id: int) -> bool:
        return rev_id in self._applied_undos

    def get_page_memory(self, page_id: int) -> PageMemory:
        page = self._pages.get(page_id)
        return PageMemory() if page is None else PageMemory.from_dict(page.to_dict())

    def get_user_memory(self, user_key: int) -> UserMemory:
        user = self._users.get(user_key)
        return UserMemory() if user is None else UserMemory.from_dict(user.to_dict())

    def record_edit_memory(
        self, rev_id: int, page_id: int, user_key: int | None, at: float, is_new: bool
    ) -> bool:
        if rev_id in self._applied_edits:
            return False
        self._applied_edits.add(rev_id)
        at = float(at)
        self._pages.setdefault(page_id, PageMemory()).saw_edit(at, user_key, is_new)
        if is_new and user_key is not None:
            self._users.setdefault(user_key, UserMemory()).saw_edit(at)
        return True

    def record_undone_memory(
        self, rev_id: int, page_id: int, user_key: int, at: float, seconds_up: float
    ) -> bool:
        if rev_id in self._applied_undos:
            return False
        self._applied_undos.add(rev_id)
        at = float(at)
        self._pages.setdefault(page_id, PageMemory()).saw_undone(at, seconds_up)
        self._users.setdefault(user_key, UserMemory()).saw_undone(at)
        return True

    def cache_rev_size(self, rev_id: int, size: int) -> None:
        self._rev_sizes[rev_id] = size

    def get_rev_size(self, rev_id: int) -> int | None:
        return self._rev_sizes.get(rev_id)

    def cache_pageviews(self, page_title: str, daily_views: float | None) -> None:
        self._pageviews[page_title] = daily_views

    def get_pageviews(self, page_title: str) -> tuple[bool, float | None]:
        return page_title in self._pageviews, self._pageviews.get(page_title)

    def record_page_revision(self, page_id: int, rev: dict) -> None:
        revisions = self._page_revisions.setdefault(page_id, {})
        revisions[rev["rev_id"]] = dict(rev)
        for old in sorted(revisions)[:-RECENT_REVISIONS]:
            del revisions[old]

    def get_recent_page_revisions(self, page_id: int, limit: int = 30) -> list[dict]:
        revisions = self._page_revisions.get(page_id, {})
        newest = sorted(revisions, reverse=True)[: max(limit, 0)]
        return [dict(revisions[rev_id]) for rev_id in newest]

    def save_pending_revert(self, rev_id: int, payload_json: str) -> None:
        self._pending_reverts[rev_id] = payload_json

    def get_pending_revert(self, rev_id: int) -> str | None:
        return self._pending_reverts.get(rev_id)

    def delete_pending_revert(self, rev_id: int) -> None:
        self._pending_reverts.pop(rev_id, None)


# KEYS[1] is the marker that makes the event count once; KEYS[2..] are memory hashes, one per
# entry of plan.updates. Each hash holds "at", the counts "c1".."cN" and the plain fields.
# The fading matches FadingCounts.read and FadingCounts.add in memory.py.
_APPLY_ONCE = """
if not redis.call('SET', KEYS[1], '1', 'NX', 'EX', ARGV[1]) then
  return 0
end
local plan = cjson.decode(ARGV[3])
local at = plan.at
for i, update in ipairs(plan.updates) do
  local key = KEYS[i + 1]
  local names = {'at'}
  for j = 1, #update.half_lives do
    names[j + 1] = 'c' .. j
  end
  local stored = redis.call('HMGET', key, unpack(names))
  local prev_at = tonumber(stored[1]) or 0
  local eff_at = math.max(at, prev_at)
  local gap = eff_at - prev_at
  local fields = {'at', string.format('%.17g', eff_at)}
  for j, hl in ipairs(update.half_lives) do
    local v = tonumber(stored[j + 1]) or 0
    if v ~= v or v == math.huge or v == -math.huge or math.abs(v) > 1e30 then
      v = 0
    end
    local faded = v ~= 0 and v * (0.5 ^ (gap / hl)) or 0
    fields[#fields + 1] = names[j + 1]
    fields[#fields + 1] = string.format('%.17g', faded + update.amounts[j])
  end
  for field, value in pairs(update.set) do
    fields[#fields + 1] = field
    fields[#fields + 1] = value
  end
  redis.call('HSET', key, unpack(fields))
  for _, field in ipairs(update.unset) do
    redis.call('HDEL', key, field)
  end
  redis.call('EXPIRE', key, ARGV[2])
end
return 1
"""


def _update(
    half_lives: tuple[float, ...],
    amounts: tuple[float, ...],
    set_fields: dict[str, str],
    unset: tuple[str, ...] = (),
) -> dict:
    return {"half_lives": half_lives, "amounts": amounts, "set": set_fields, "unset": unset}


def _optional(value: str | None, cast):
    return None if value is None else cast(value)


def _safe_count(raw: str | None) -> float:
    value = float(raw) if raw is not None else 0.0
    return value if math.isfinite(value) and abs(value) <= MAX_STORED_COUNT else 0.0


def _counts(stored: dict[str, str], half_lives: tuple[float, ...]) -> dict:
    return {
        "half_lives": half_lives,
        "values": [_safe_count(stored.get(f"c{i}")) for i in range(1, len(half_lives) + 1)],
        "at": float(stored.get("at", 0.0)),
    }


class RedisStateStore(_Closing):
    def __init__(self, redis_url: str, key_prefix: str = "tr"):
        self._redis = redis.Redis.from_url(redis_url, decode_responses=True)
        self._prefix = key_prefix
        self._apply_once = self._redis.register_script(_APPLY_ONCE)

    def _key(self, *parts: object) -> str:
        return ":".join([self._prefix, *map(str, parts)])

    def is_edit_applied(self, rev_id: int) -> bool:
        return bool(self._redis.exists(self._key("applied", "edit", rev_id)))

    def is_undo_applied(self, rev_id: int) -> bool:
        return bool(self._redis.exists(self._key("applied", "undo", rev_id)))

    def get_page_memory(self, page_id: int) -> PageMemory:
        stored = self._redis.hgetall(self._key("page", page_id))
        return PageMemory.from_dict(
            {
                "counts": _counts(stored, PAGE_HALF_LIVES),
                "last_edit": _optional(stored.get("last_edit"), float),
                "last_undone": _optional(stored.get("last_undone"), float),
                "last_user": _optional(stored.get("last_user"), int),
                "last_was_new": stored.get("last_was_new") == "1",
            }
        )

    def get_user_memory(self, user_key: int) -> UserMemory:
        stored = self._redis.hgetall(self._key("user", user_key))
        return UserMemory.from_dict(
            {
                "counts": _counts(stored, USER_HALF_LIVES),
                "last_edit": _optional(stored.get("last_edit"), float),
            }
        )

    def _apply(self, marker: str, at: float, updates: list[tuple[str, dict]]) -> bool:
        keys = [marker, *(key for key, _ in updates)]
        plan = json.dumps({"at": at, "updates": [update for _, update in updates]})
        return self._apply_once(keys=keys, args=[APPLIED_TTL, MEMORY_TTL, plan]) == 1

    def record_edit_memory(
        self, rev_id: int, page_id: int, user_key: int | None, at: float, is_new: bool
    ) -> bool:
        at = float(at)
        page_fields = {"last_edit": repr(at), "last_was_new": "1" if is_new else "0"}
        if user_key is not None:
            page_fields["last_user"] = str(user_key)
        amounts = PageMemory.NEW if is_new else PageMemory.EXPERIENCED
        unset = () if user_key is not None else ("last_user",)
        updates = [
            (self._key("page", page_id), _update(PAGE_HALF_LIVES, amounts, page_fields, unset))
        ]
        if is_new and user_key is not None:
            user_update = _update(USER_HALF_LIVES, UserMemory.EDIT, {"last_edit": repr(at)})
            updates.append((self._key("user", user_key), user_update))
        return self._apply(self._key("applied", "edit", rev_id), at, updates)

    def record_undone_memory(
        self, rev_id: int, page_id: int, user_key: int, at: float, seconds_up: float
    ) -> bool:
        at = float(at)
        page_amounts = _amounts(PAGE_COUNTS, undone=1.0, hours_to_undo=seconds_up / HOUR)
        updates = [
            (
                self._key("page", page_id),
                _update(PAGE_HALF_LIVES, page_amounts, {"last_undone": repr(at)}),
            ),
            (self._key("user", user_key), _update(USER_HALF_LIVES, UserMemory.UNDONE, {})),
        ]
        return self._apply(self._key("applied", "undo", rev_id), at, updates)

    def cache_rev_size(self, rev_id: int, size: int) -> None:
        self._redis.set(self._key("rev_size", rev_id), size, ex=CACHE_TTL)

    def get_rev_size(self, rev_id: int) -> int | None:
        return _optional(self._redis.get(self._key("rev_size", rev_id)), int)

    def cache_pageviews(self, page_title: str, daily_views: float | None) -> None:
        self._redis.set(self._key("pageviews", page_title), json.dumps(daily_views), ex=CACHE_TTL)

    def get_pageviews(self, page_title: str) -> tuple[bool, float | None]:
        stored = self._redis.get(self._key("pageviews", page_title))
        return (False, None) if stored is None else (True, json.loads(stored))

    def record_page_revision(self, page_id: int, rev: dict) -> None:
        key, rev_id = self._key("page_revisions", page_id), rev["rev_id"]
        with self._redis.pipeline() as pipe:
            pipe.zremrangebyscore(key, rev_id, rev_id)
            pipe.zadd(key, {json.dumps(rev, sort_keys=True): rev_id})
            pipe.zremrangebyrank(key, 0, -RECENT_REVISIONS - 1)
            pipe.expire(key, PAGE_REVISIONS_TTL)
            pipe.execute()

    def get_recent_page_revisions(self, page_id: int, limit: int = 30) -> list[dict]:
        if limit <= 0:
            return []
        stored = self._redis.zrange(self._key("page_revisions", page_id), 0, limit - 1, desc=True)
        return [json.loads(rev) for rev in stored]

    def save_pending_revert(self, rev_id: int, payload_json: str) -> None:
        self._redis.set(self._key("pending_revert", rev_id), payload_json, ex=int(HOUR))

    def get_pending_revert(self, rev_id: int) -> str | None:
        return self._redis.get(self._key("pending_revert", rev_id))

    def delete_pending_revert(self, rev_id: int) -> None:
        self._redis.delete(self._key("pending_revert", rev_id))

    def close(self) -> None:
        self._redis.close()


class PredictionStore(Protocol):
    def ensure_schema(self) -> None: ...

    def insert_prediction(self, pred: PredictionRecord) -> bool:
        """True if newly stored. An existing prediction is never changed."""
        ...

    def get_prediction(self, rev_id: int) -> dict | None: ...

    def recent_predictions(self, limit: int = 50, flagged_only: bool = False) -> list[dict]: ...

    def record_seen_revision(
        self,
        rev_id: int,
        page_id: int,
        user_key: int | None,
        edit_at: int,
        rev_sha1: str | None,
        is_new: bool,
        is_bot: bool,
        is_cluebot: bool,
        is_restore: bool,
    ) -> None: ...

    def get_seen_revision(self, rev_id: int) -> dict | None: ...

    def get_page_revisions(self, page_id: int, limit: int = 30) -> list[dict]: ...

    def insert_outcome(self, outcome: OutcomeRecord) -> bool: ...

    def get_outcome(self, rev_id: int) -> dict | None: ...

    def has_outcome_for_undo(self, undo_rev_id: int) -> bool: ...

    def mark_undo_reversed(
        self, undo_rev_id: int, reversed_at: int, horizon_seconds: int = SETTLE_HORIZON
    ) -> int:
        """Mark junk outcomes whose undo was itself reversed within the horizon. Returns how
        many outcomes changed."""
        ...

    def settle_expired_predictions(
        self, now_epoch: float, horizon_seconds: int = SETTLE_HORIZON
    ) -> int:
        """Label predictions that survived the horizon without being undone as not junk."""
        ...

    def insert_rival_prediction(self, rival: RivalRecord) -> bool: ...

    def prune_seen_revisions(self, older_than_epoch: int) -> int: ...

    def live_summary(self) -> dict: ...

    def close(self) -> None: ...


def _prediction_row(pred: PredictionRecord) -> dict:
    row = asdict(pred)
    row["top_factors"] = [[name, weight] for name, weight in pred.top_factors]
    return row


class InMemoryPredictionStore(_Closing):
    def __init__(self):
        self._predictions: dict[int, dict] = {}
        self._outcomes: dict[int, dict] = {}
        self._rivals: dict[tuple[int, str], dict] = {}
        self._seen: dict[int, dict] = {}

    def ensure_schema(self) -> None:
        pass

    def insert_prediction(self, pred: PredictionRecord) -> bool:
        if pred.rev_id in self._predictions:
            return False
        self._predictions[pred.rev_id] = _prediction_row(pred)
        return True

    def get_prediction(self, rev_id: int) -> dict | None:
        row = self._predictions.get(rev_id)
        return None if row is None else copy.deepcopy(row)

    def recent_predictions(self, limit: int = 50, flagged_only: bool = False) -> list[dict]:
        rows = [row for row in self._predictions.values() if row["flagged"] or not flagged_only]
        rows.sort(key=lambda row: (row["edit_at"], row["rev_id"]), reverse=True)
        return [copy.deepcopy(row) for row in rows[: max(limit, 0)]]

    def record_seen_revision(
        self,
        rev_id: int,
        page_id: int,
        user_key: int | None,
        edit_at: int,
        rev_sha1: str | None,
        is_new: bool,
        is_bot: bool,
        is_cluebot: bool,
        is_restore: bool,
    ) -> None:
        self._seen.setdefault(
            rev_id,
            {
                "rev_id": rev_id,
                "page_id": page_id,
                "user_key": user_key,
                "edit_at": edit_at,
                "rev_sha1": rev_sha1,
                "is_new": is_new,
                "is_bot": is_bot,
                "is_cluebot": is_cluebot,
                "is_restore": is_restore,
            },
        )

    def get_seen_revision(self, rev_id: int) -> dict | None:
        row = self._seen.get(rev_id)
        return None if row is None else dict(row)

    def get_page_revisions(self, page_id: int, limit: int = 30) -> list[dict]:
        rows = [row for row in self._seen.values() if row["page_id"] == page_id]
        rows.sort(key=lambda row: (row["edit_at"], row["rev_id"]), reverse=True)
        return [dict(row) for row in rows[: max(limit, 0)]]

    def insert_outcome(self, outcome: OutcomeRecord) -> bool:
        if outcome.rev_id in self._outcomes:
            return False
        self._outcomes[outcome.rev_id] = asdict(outcome)
        return True

    def get_outcome(self, rev_id: int) -> dict | None:
        row = self._outcomes.get(rev_id)
        return None if row is None else dict(row)

    def has_outcome_for_undo(self, undo_rev_id: int) -> bool:
        return any(row["undo_rev_id"] == undo_rev_id for row in self._outcomes.values())

    def mark_undo_reversed(
        self, undo_rev_id: int, reversed_at: int, horizon_seconds: int = SETTLE_HORIZON
    ) -> int:
        changed = 0
        for row in self._outcomes.values():
            if (
                row["undo_rev_id"] == undo_rev_id
                and row["junk"]
                and row["reverted_at"] is not None
                and reversed_at - row["reverted_at"] <= horizon_seconds
                and row["undo_stood"] is not False
            ):
                row["undo_stood"] = False
                changed += 1
        return changed

    def settle_expired_predictions(
        self, now_epoch: float, horizon_seconds: int = SETTLE_HORIZON
    ) -> int:
        expired = [
            rev_id
            for rev_id, row in self._predictions.items()
            if rev_id not in self._outcomes and row["edit_at"] + horizon_seconds <= now_epoch
        ]
        for rev_id in expired:
            settled = OutcomeRecord(
                rev_id, float(now_epoch), junk=False, label_source="settled_48h"
            )
            self._outcomes[rev_id] = asdict(settled)
        return len(expired)

    def insert_rival_prediction(self, rival: RivalRecord) -> bool:
        key = (rival.rev_id, rival.model_name)
        if key in self._rivals:
            return False
        self._rivals[key] = asdict(rival)
        return True

    def prune_seen_revisions(self, older_than_epoch: int) -> int:
        old = [rev_id for rev_id, row in self._seen.items() if row["edit_at"] < older_than_epoch]
        for rev_id in old:
            del self._seen[rev_id]
        return len(old)

    def live_summary(self) -> dict:
        predictions, outcomes = self._predictions.values(), self._outcomes.values()
        latencies = [row["latency_ms"] for row in predictions]
        return {
            "predictions": len(predictions),
            "flagged": sum(row["flagged"] for row in predictions),
            "outcomes": len(outcomes),
            "junk": sum(row["junk"] for row in outcomes),
            "cluebot_junk": sum(row["junk"] and row["undone_by_cluebot"] for row in outcomes),
            "rival_scored": sum(row["risk"] is not None for row in self._rivals.values()),
            "median_latency_ms": float(statistics.median(latencies)) if latencies else None,
        }


def _insert_sql(table: str, columns: tuple[str, ...], conflict: str) -> str:
    placeholders = ", ".join(f"%({column})s" for column in columns)
    return (
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT ({conflict}) DO NOTHING RETURNING 1"
    )


_INSERT_PREDICTION = _insert_sql(
    "predictions", tuple(f.name for f in fields(PredictionRecord)), "rev_id"
)
_INSERT_OUTCOME = _insert_sql("outcomes", tuple(f.name for f in fields(OutcomeRecord)), "rev_id")
_INSERT_RIVAL = _insert_sql(
    "rival_predictions", tuple(f.name for f in fields(RivalRecord)), "rev_id, model_name"
)

_SUMMARY = """
SELECT
    (SELECT count(*) FROM predictions) AS predictions,
    (SELECT count(*) FROM predictions WHERE flagged) AS flagged,
    (SELECT count(*) FROM outcomes) AS outcomes,
    (SELECT count(*) FROM outcomes WHERE junk) AS junk,
    (SELECT count(*) FROM outcomes WHERE junk AND undone_by_cluebot) AS cluebot_junk,
    (SELECT count(*) FROM rival_predictions WHERE risk IS NOT NULL) AS rival_scored,
    (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) FROM predictions)
        AS median_latency_ms
"""


class PostgresStore(_Closing):
    def __init__(self, dsn: str):
        self._conn = psycopg.connect(dsn, autocommit=True, row_factory=dict_row)

    def _one(self, query: str, params: dict | tuple = ()) -> dict | None:
        return self._conn.execute(query, params).fetchone()

    def _all(self, query: str, params: dict | tuple = ()) -> list[dict]:
        return self._conn.execute(query, params).fetchall()

    def _count(self, query: str, params: dict | tuple = ()) -> int:
        return self._conn.execute(query, params).rowcount

    def ensure_schema(self) -> None:
        self._conn.execute(SCHEMA_SQL.read_text())

    def insert_prediction(self, pred: PredictionRecord) -> bool:
        row = _prediction_row(pred)
        row["top_factors"], row["features"] = Jsonb(row["top_factors"]), Jsonb(row["features"])
        return self._one(_INSERT_PREDICTION, row) is not None

    def get_prediction(self, rev_id: int) -> dict | None:
        return self._one("SELECT * FROM predictions WHERE rev_id = %s", (rev_id,))

    def recent_predictions(self, limit: int = 50, flagged_only: bool = False) -> list[dict]:
        return self._all(
            "SELECT * FROM predictions WHERE flagged OR NOT %s "
            "ORDER BY edit_at DESC, rev_id DESC LIMIT %s",
            (flagged_only, max(limit, 0)),
        )

    def record_seen_revision(
        self,
        rev_id: int,
        page_id: int,
        user_key: int | None,
        edit_at: int,
        rev_sha1: str | None,
        is_new: bool,
        is_bot: bool,
        is_cluebot: bool,
        is_restore: bool,
    ) -> None:
        self._conn.execute(
            "INSERT INTO seen_revisions (rev_id, page_id, user_key, edit_at, rev_sha1, is_new, "
            "is_bot, is_cluebot, is_restore) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (rev_id) DO NOTHING",
            (rev_id, page_id, user_key, edit_at, rev_sha1, is_new, is_bot, is_cluebot, is_restore),
        )

    def get_seen_revision(self, rev_id: int) -> dict | None:
        return self._one("SELECT * FROM seen_revisions WHERE rev_id = %s", (rev_id,))

    def get_page_revisions(self, page_id: int, limit: int = 30) -> list[dict]:
        return self._all(
            "SELECT * FROM seen_revisions WHERE page_id = %s "
            "ORDER BY edit_at DESC, rev_id DESC LIMIT %s",
            (page_id, max(limit, 0)),
        )

    def insert_outcome(self, outcome: OutcomeRecord) -> bool:
        return self._one(_INSERT_OUTCOME, asdict(outcome)) is not None

    def get_outcome(self, rev_id: int) -> dict | None:
        return self._one("SELECT * FROM outcomes WHERE rev_id = %s", (rev_id,))

    def has_outcome_for_undo(self, undo_rev_id: int) -> bool:
        return (
            self._one("SELECT 1 FROM outcomes WHERE undo_rev_id = %s LIMIT 1", (undo_rev_id,))
            is not None
        )

    def mark_undo_reversed(
        self, undo_rev_id: int, reversed_at: int, horizon_seconds: int = SETTLE_HORIZON
    ) -> int:
        return self._count(
            "UPDATE outcomes SET undo_stood = FALSE "
            "WHERE undo_rev_id = %(undo)s AND junk AND reverted_at IS NOT NULL "
            "AND %(reversed_at)s - reverted_at <= %(horizon)s "
            "AND undo_stood IS DISTINCT FROM FALSE",
            {"undo": undo_rev_id, "reversed_at": reversed_at, "horizon": horizon_seconds},
        )

    def settle_expired_predictions(
        self, now_epoch: float, horizon_seconds: int = SETTLE_HORIZON
    ) -> int:
        return self._count(
            "INSERT INTO outcomes (rev_id, settled_at, junk, label_source) "
            "SELECT p.rev_id, %(now)s, FALSE, 'settled_48h' FROM predictions p "
            "WHERE p.edit_at + %(horizon)s <= %(now)s "
            "AND NOT EXISTS (SELECT 1 FROM outcomes o WHERE o.rev_id = p.rev_id) "
            "ON CONFLICT (rev_id) DO NOTHING",
            {"now": float(now_epoch), "horizon": horizon_seconds},
        )

    def insert_rival_prediction(self, rival: RivalRecord) -> bool:
        return self._one(_INSERT_RIVAL, asdict(rival)) is not None

    def prune_seen_revisions(self, older_than_epoch: int) -> int:
        return self._count("DELETE FROM seen_revisions WHERE edit_at < %s", (older_than_epoch,))

    def live_summary(self) -> dict:
        return self._one(_SUMMARY)

    def close(self) -> None:
        self._conn.close()
