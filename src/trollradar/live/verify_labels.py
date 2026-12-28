"""Check the live label against the history label on a sample of past new-user edits.

Live, an edit is known to be undone when Wikipedia adds the `mw-reverted` tag. Training used the
history's own answer: undone by someone else within 48 hours. This asks Wikipedia for the current
tags of past edits and measures how well the two agree, with and without also checking who undid
the edit and when. It also checks that the live tag flags match the history's.

Who undid an edit is found the way the history finds it: the first later version identical to a
version from before the edit. Usernames are hashed as soon as they arrive and never kept.
"""

import argparse
import time
from collections.abc import Iterator

import duckdb
import httpx
import pandas as pd

from trollradar import facts
from trollradar.features import NEW_USER_MAX_EARLIER_EDITS, TAG_FEATURES
from trollradar.http import client
from trollradar.live.schema import REVERTED_TAG, extract_tag_flags, parse_iso_epoch
from trollradar.training.download import EDITS_DIR, to_epoch, user_key

API = "https://en.wikipedia.org/w/api.php"
COMMAND = "uv run python -m trollradar.live.verify_labels"
JUNK_WITHIN = 48 * 3600
BATCH = 50  # the most revisions one call may ask for
PAUSE = 0.15  # seconds between calls (~4-5 req/s with round-trip latency; maxlag=5 stays polite)
TRIES = 5
EARLIER_VERSIONS = 20
LATER_VERSIONS = 50


def sample_edits(month: str, sample: int, self_reverts: int) -> pd.DataFrame:
    """Random scored new-user edits, plus extra edits their own author undid within 48 hours.

    Edits from the last two days of the month are left out, so every 48-hour answer is in the file.
    """
    path = EDITS_DIR / f"{month}.parquet"
    year, number = map(int, month.split("-"))
    next_month = f"{year + number // 12}-{number % 12 + 1:02d}"
    cutoff = to_epoch(f"{next_month}-01 00:00:00") - JUNK_WITHIN
    answered = f"""
        with undoers as (
            select rev_id as undo_id, user_key as undone_by from '{path}' where is_restore
        ),
        scored as (
            select e.rev_id, e.user_key, e.is_restore, e.mobile, e.visual_editor, e.filter_tag,
                   coalesce(e.reverted and e.reverted_after <= {JUNK_WITHIN}, false) as in_time,
                   u.undone_by
            from '{path}' e left join undoers u on e.reverted_by = u.undo_id
            where not e.is_bot and not e.hidden and e.user_key is not null
              and coalesce(e.page_edits, 1) > 1
              and (e.logged_out or coalesce(e.edit_count, 1) - 1 <= {NEW_USER_MAX_EARLIER_EDITS})
              and e."at" < {cutoff}
        )
        select rev_id, user_key, is_restore, mobile, visual_editor, filter_tag,
               coalesce(in_time and undone_by != user_key, false) as junk,
               coalesce(in_time and undone_by = user_key, false) as self_reverted_48h
        from scored
    """
    random = duckdb.sql(f"""
        select *, true as in_random from ({answered}) order by hash(rev_id) limit {sample}
    """).df()
    extra = duckdb.sql(f"""
        select *, false as in_random from ({answered})
        where self_reverted_48h order by hash(rev_id) limit {self_reverts}
    """).df()
    extra = extra[~extra["rev_id"].isin(random["rev_id"])]
    return pd.concat([random, extra], ignore_index=True)


def ask(http: httpx.Client, params: dict) -> dict:
    """One API call, paced, retried when the server is busy or asks us to slow down."""
    params = params | {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5"}
    for attempt in range(TRIES):
        time.sleep(PAUSE)
        try:
            reply = http.get(API, params=params)
        except httpx.TransportError:
            time.sleep(2**attempt)
            continue
        if reply.status_code == 200:
            body = reply.json()
            if (body.get("error") or {}).get("code") != "maxlag":
                if "error" in body:
                    raise RuntimeError(f"API error: {body['error']}")
                return body
        time.sleep(float(reply.headers.get("retry-after", 2**attempt)))
    raise RuntimeError(f"API kept failing for {params}")


def chunks(items: list[int], size: int = BATCH) -> Iterator[list[int]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def current_tags(http: httpx.Client, rev_ids: list[int]) -> dict[int, tuple[int, list[str]]]:
    """rev_id -> (page_id, tags) for every revision that is still public."""
    found = {}
    for batch in chunks(rev_ids):
        ids = "|".join(map(str, batch))
        body = ask(http, {"prop": "revisions", "revids": ids, "rvprop": "ids|tags"})
        for page in body.get("query", {}).get("pages", []):
            for revision in page.get("revisions", []):
                found[revision["revid"]] = (page["pageid"], revision.get("tags", []))
    return found


def _versions(http: httpx.Client, page_id: int, rev_id: int, direction: str, limit: int) -> list:
    body = ask(
        http,
        {
            "prop": "revisions",
            "pageids": page_id,
            "rvstartid": rev_id,
            "rvdir": direction,
            "rvlimit": limit,
            "rvprop": "ids|timestamp|user|userid|sha1",
        },
    )
    pages = body.get("query", {}).get("pages", [])
    return pages[0].get("revisions", []) if pages else []


def _key(revision: dict) -> int | None:
    if revision.get("userhidden"):
        return None
    user_id = revision.get("userid")
    return user_key(str(user_id) if user_id else "", revision.get("user", ""))


def undone_by_someone_else_in_time(http: httpx.Client, page_id: int, rev_id: int) -> bool:
    """Whether someone other than the author restored an earlier version within 48 hours."""
    older = _versions(http, page_id, rev_id, "older", EARLIER_VERSIONS)
    newer = _versions(http, page_id, rev_id, "newer", LATER_VERSIONS)
    if not older or older[0]["revid"] != rev_id or "sha1" not in older[0]:
        return False
    edit = older[0]
    before = {version["sha1"] for version in older[1:] if "sha1" in version} - {edit["sha1"]}
    for later in newer[1:]:
        if later.get("sha1") in before:
            seconds = parse_iso_epoch(later["timestamp"]) - parse_iso_epoch(edit["timestamp"])
            undoer, author = _key(later), _key(edit)
            return (
                seconds <= JUNK_WITHIN
                and undoer is not None
                and author is not None
                and undoer != author
            )
    return False


def agreement(predicted: pd.Series, actual: pd.Series) -> dict[str, float | None]:
    hits = int((predicted & actual).sum())
    return {
        "precision": round(hits / predicted.sum(), 3) if predicted.sum() else None,
        "recall": round(hits / actual.sum(), 3) if actual.sum() else None,
        "agreement": round(float((predicted == actual).mean()), 3) if len(actual) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2026-10")
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--self-reverts", type=int, default=200)
    args = parser.parse_args()

    edits = sample_edits(args.month, args.sample, args.self_reverts)
    print(f"{len(edits):,} edits sampled", flush=True)
    with client(timeout=30) as http:
        live = current_tags(http, edits["rev_id"].tolist())
        edits = edits.assign(public=edits["rev_id"].isin(live))
        public = edits[edits["public"]].copy()
        tags = public["rev_id"].map(lambda rev: live[rev][1])
        public["tagged"] = tags.map(lambda found: REVERTED_TAG in found)
        flags = pd.DataFrame(tags.map(extract_tag_flags).tolist(), index=public.index)
        public[[f"live_{name}" for name in TAG_FEATURES]] = flags
        filtered = []
        for count, row in enumerate(public.itertuples(), 1):
            page_id = live[row.rev_id][0]
            filtered.append(
                bool(row.tagged) and undone_by_someone_else_in_time(http, page_id, row.rev_id)
            )
            if count % 200 == 0:
                print(f"{count:,} of {len(public):,} checked", flush=True)
        public["filtered"] = filtered

    random = public[public["in_random"]]
    raw = agreement(random["tagged"], random["junk"])
    rule = agreement(random["filtered"], random["junk"])
    self_reverted = public[public["self_reverted_48h"]]
    sampled = edits[edits["in_random"]]
    results = [
        ("Random new-user edits sampled", len(sampled)),
        ("Of those, deleted or no longer public", int((~sampled["public"]).sum())),
        ("Random edits checked against the live API", len(random)),
        ("History 48h junk share in the checked sample", round(float(random["junk"].mean()), 3)),
        ("Raw mw-reverted tag vs history junk: precision", raw["precision"]),
        ("Raw mw-reverted tag vs history junk: recall", raw["recall"]),
        ("Raw mw-reverted tag vs history junk: agreement", raw["agreement"]),
        ("Tag + undone by someone else within 48h vs junk: precision", rule["precision"]),
        ("Tag + undone by someone else within 48h vs junk: recall", rule["recall"]),
        ("Tag + undone by someone else within 48h vs junk: agreement", rule["agreement"]),
        ("Self-reverted (48h) edits checked", len(self_reverted)),
        (
            "Share of self-reverted edits carrying mw-reverted",
            round(float(self_reverted["tagged"].mean()), 3) if len(self_reverted) else None,
        ),
        (
            "Share of self-reverted edits still flagged after undoer check",
            round(float(self_reverted["filtered"].mean()), 3) if len(self_reverted) else None,
        ),
    ]
    results += [
        (
            f"Live tag flag {name} agrees with history",
            round(float((random[f"live_{name}"] == random[name]).mean()), 3),
        )
        for name in TAG_FEATURES
    ]
    path = facts.record("m2-label-parity", COMMAND, results)
    for what, value in results:
        print(f"{what}: {value}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
