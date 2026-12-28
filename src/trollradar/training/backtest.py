"""The October 2026 test, run once after every choice was frozen on September.

Compares us with Wikipedia's AI on a random sample from all pages, and with ClueBot NG on every
new-user edit of the month.
"""

import argparse

import duckdb
import numpy as np
import pandas as pd

from trollradar.facts import record
from trollradar.features import NEW_USER_MAX_EARLIER_EDITS
from trollradar.metrics import (
    calibration,
    cutoff_for_recall,
    gain_interval,
    pr_auc,
    precision_and_recall,
)
from trollradar.training.build import JUNK_WITHIN
from trollradar.training.download import EDITS_DIR
from trollradar.training.model import (
    CHOSEN,
    MODEL_PATH,
    TEST,
    TRAIN,
    VALIDATE,
    check_answers_known,
    fit,
    load,
    risk,
)
from trollradar.training.rival import SCORES

COMMAND = "uv run python -m trollradar.training.backtest"
WEEK = 7 * 24 * 3600


def undo_fates(edits_path: str) -> pd.DataFrame:
    """For each undone edit: who undid it, and whether that undo stood.

    An undo did not stand if an account that is not a new user reversed it within 48 hours.
    """
    return duckdb.sql(f"""
        with edits as (from '{edits_path}')
        select e.rev_id, undo.is_cluebot as by_cluebot,
            not coalesce(
                undo.reverted and undo.reverted_after <= {JUNK_WITHIN}
                and not back.logged_out and back.user_key is not null
                and (back.is_bot
                     or coalesce(back.edit_count, 1) - 1 > {NEW_USER_MAX_EARLIER_EDITS}),
                false
            ) as undo_stood
        from edits e
        join edits undo on e.reverted_by = undo.rev_id
        left join edits back on undo.reverted_by = back.rev_id
    """).df()


def against_wikipedia_ai(sample: pd.DataFrame) -> list[tuple[str, object]]:
    junk, ours, theirs = (sample[c].to_numpy() for c in ("junk", "ours", "theirs"))
    low, high = gain_interval(junk, ours, theirs, sample["page_id"].to_numpy())
    facts = [
        ("Random October edits scored by both", f"{len(sample):,}"),
        ("Share of them that were junk", f"{junk.mean():.3f}"),
        ("PR-AUC, us", f"{pr_auc(junk, ours):.3f}"),
        ("PR-AUC, Wikipedia's AI", f"{pr_auc(junk, theirs):.3f}"),
        ("Our lead in PR-AUC", f"{pr_auc(junk, ours) - pr_auc(junk, theirs):+.3f}"),
        ("95% interval of our lead", f"{low:+.3f} to {high:+.3f}"),
    ]
    week = (sample["at"] - sample["at"].min()) // WEEK
    for number, rows in sample.groupby(week):
        scores = [pr_auc(rows["junk"], rows[who]) for who in ("ours", "theirs")]
        facts.append(
            (f"Week {number + 1} PR-AUC, us vs Wikipedia's AI", "{:.3f} vs {:.3f}".format(*scores))
        )
    for share in (0.25, 0.5, 0.75):
        right, false_alarms = [], []
        for scores in (ours, theirs):
            flagged = scores >= cutoff_for_recall(junk, scores, share)
            right.append(precision_and_recall(junk, flagged)[0])
            false_alarms.append(int(np.sum(flagged & ~junk)))
        facts += [
            (
                f"Flags that were right when catching {share:.0%} of junk, us vs Wikipedia's AI",
                f"{right[0]:.1%} vs {right[1]:.1%}",
            ),
            (
                f"False alarms when catching {share:.0%} of junk, us vs Wikipedia's AI",
                f"{false_alarms[0]:,} vs {false_alarms[1]:,}",
            ),
        ]
    return facts


def against_cluebot(month: pd.DataFrame) -> list[tuple[str, object]]:
    right = (month["junk"] & month["undo_stood"]).to_numpy()
    bot = month["by_cluebot"].to_numpy()
    top = np.zeros(len(month), dtype=bool)
    top[np.argsort(-month["ours"].to_numpy(), kind="stable")[: bot.sum()]] = True
    return [
        ("New-user edits undone by ClueBot NG in the test month", f"{bot.sum():,}"),
        ("ClueBot NG flags that were right", f"{right[bot].mean():.1%}"),
        ("Our flags that were right, at the same number of flags", f"{right[top].mean():.1%}"),
        ("Share of all junk ClueBot NG undid", f"{(bot & right).sum() / right.sum():.1%}"),
        ("Junk later put back by an experienced editor", f"{undo_reversed(month):.1%}"),
    ]


def undo_reversed(month: pd.DataFrame) -> float:
    return float(1 - month.loc[month["junk"], "undo_stood"].mean())


def whole_month(month: pd.DataFrame, cutoff: float) -> list[tuple[str, object]]:
    junk, ours = month["junk"].to_numpy(), month["ours"].to_numpy()
    flagged = ours >= cutoff
    precision, recall = precision_and_recall(junk, flagged)
    up = month.loc[junk & flagged, "seconds_up"] / 60
    facts = [
        ("New-user edits in the test month", f"{len(month):,}"),
        ("PR-AUC on all of them, us", f"{pr_auc(junk, ours):.3f}"),
        ("Flagging cut-off, set on September to catch half the junk", f"{cutoff:.3f}"),
        ("At that cut-off: flags that were right", f"{precision:.1%}"),
        ("At that cut-off: junk caught", f"{recall:.1%}"),
        ("Flagged junk: typical minutes it stayed up", f"{up.median():.1f}"),
        ("Flagged junk that stayed up more than 10 minutes", f"{(up > 10).mean():.1%}"),
        ("Flagged junk that stayed up more than 1 hour", f"{(up > 60).mean():.1%}"),
    ]
    for edits, predicted, actual in calibration(junk, ours):
        facts.append(
            (f"Predicted {predicted:.0%} risk ({edits:,} edits): were junk", f"{actual:.0%}")
        )
    return facts


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    train, september, month = (load(period) for period in (TRAIN, VALIDATE, TEST))
    check_answers_known(train, september)
    model = fit(train, CHOSEN)
    model.save_model(MODEL_PATH)
    september_junk, september_risk = september["junk"].to_numpy(), risk(model, september)
    cutoff = cutoff_for_recall(september_junk, september_risk, 0.5)

    month["ours"] = risk(model, month)
    month = month.merge(
        undo_fates(str(EDITS_DIR / f"{TEST[0][:7]}.parquet")), on="rev_id", how="left"
    )
    month["by_cluebot"] = month["by_cluebot"].eq(True)
    month["undo_stood"] = month["undo_stood"].eq(True)

    asked = pd.read_parquet(SCORES).rename(columns={"risk": "theirs"})
    sample = month.merge(asked.dropna(subset=["theirs"]), on="rev_id")
    facts = [
        ("September PR-AUC of the frozen model", f"{pr_auc(september_junk, september_risk):.3f}"),
        *against_wikipedia_ai(sample),
        ("Sampled edits left out because they are no longer public", asked["theirs"].isna().sum()),
        *whole_month(month, cutoff),
        *against_cluebot(month),
    ]
    facts = [(what, value if isinstance(value, str) else int(value)) for what, value in facts]
    record("m1-backtest", COMMAND, facts)
    for what, value in facts:
        print(f"{what}: {value}")


if __name__ == "__main__":
    main()
