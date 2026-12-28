"""Make every modelling choice on September 2026, so October stays untouched.

Prints how well each option ranks September's edits. The winner is written into
`model.CHOSEN` by hand.
"""

import argparse
import time
from dataclasses import replace

from trollradar.facts import record
from trollradar.features import EDIT_FEATURES, FEATURES, TAG_FEATURES
from trollradar.memory import PAGE_FEATURES, USER_FEATURES
from trollradar.metrics import pr_auc
from trollradar.training.download import to_epoch
from trollradar.training.model import TRAIN, VALIDATE, Settings, check_answers_known, fit, load
from trollradar.training.model import risk as score


def without(*names: str) -> Settings:
    return Settings(features=tuple(name for name in FEATURES if name not in names))


OPTIONS = {
    "everything": Settings(),
    "without the edit tags": without(*TAG_FEATURES),
    "without page age and page edit count": without("page_age_days", "page_earlier_edits"),
    "without tags, page age and page edit count": without(
        *TAG_FEATURES, "page_age_days", "page_earlier_edits"
    ),
    "only the edit itself": Settings(features=(*EDIT_FEATURES, *TAG_FEATURES)),
    "without page memory": without(*PAGE_FEATURES),
    "without user memory": without(*USER_FEATURES),
    "deeper trees (8)": replace(Settings(), depth=8),
    "more trees (1000, half the step)": replace(Settings(), trees=1000, learning_rate=0.05),
}
SHORTER_HISTORY = {"1 month": "2026-08-01", "3 months": "2026-06-01"}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    train, scored = load(TRAIN), load(VALIDATE)
    check_answers_known(train, scored)
    junk = scored["junk"].to_numpy()
    facts = [
        ("Training edits", f"{len(train):,}"),
        ("September edits scored", f"{len(scored):,}"),
        ("Share of September edits that were junk", f"{junk.mean():.3f}"),
    ]

    def compare(name: str, rows, settings: Settings) -> None:
        started = time.monotonic()
        result = f"{pr_auc(junk, score(fit(rows, settings), scored)):.4f}"
        print(name, result, f"{time.monotonic() - started:.0f}s", flush=True)
        facts.append((f"September PR-AUC, {name}", result))

    for name, settings in OPTIONS.items():
        compare(name, train, settings)
    for name, first in SHORTER_HISTORY.items():
        recent = train[train["at"] >= to_epoch(f"{first} 00:00:00")]
        compare(f"trained on the last {name} only", recent, Settings())
    record("m1-choices", "uv run python -m trollradar.training.tune", facts)


if __name__ == "__main__":
    main()
