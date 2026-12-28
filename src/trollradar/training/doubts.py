"""Questions asked after the October result, to check the lead is not an accident of the setup.

Nothing here was used to choose or change the model.
"""

import argparse

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb

from trollradar.facts import record
from trollradar.metrics import gain_interval, pr_auc
from trollradar.training.download import EDITS_DIR
from trollradar.training.model import MODEL_PATH, TEST, load, risk
from trollradar.training.rival import SCORES


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    sample = load(TEST).merge(pd.read_parquet(SCORES).dropna(), on="rev_id", suffixes=("", "_ai"))
    sample["ours"] = risk(xgb.Booster(model_file=MODEL_PATH), sample)
    ever_undone = duckdb.sql(f"""
        select rev_id, reverted from '{EDITS_DIR / (TEST[0][:7] + ".parquet")}'
    """).df()
    sample = sample.merge(ever_undone, on="rev_id")

    everyone = np.ones(len(sample), dtype=bool)
    logged_out = sample["logged_out"].eq(1).to_numpy()
    tagged = sample["filter_tag"].eq(1).to_numpy()
    restore = sample["is_restore"].eq(1).to_numpy()
    remembered = sample["user_edits_30d"].gt(0).to_numpy()
    questions = {
        "junk means undone by anyone, at any time": (everyone, "reverted"),
        "logged-out editors only": (logged_out, "junk"),
        "new registered accounts only": (~logged_out, "junk"),
        "edits with no warning tag and that undo nothing": (~tagged & ~restore, "junk"),
        "editors we had not seen before": (~remembered, "junk"),
        "editors we had seen before": (remembered, "junk"),
    }
    facts = []
    for question, (rows, answer) in questions.items():
        part = sample[rows]
        junk = part[answer].to_numpy(dtype=bool)
        ours, theirs = part["ours"].to_numpy(), part["risk"].to_numpy()
        low, high = gain_interval(junk, ours, theirs, part["page_id"].to_numpy(), rounds=300)
        facts.append(
            (
                f"PR-AUC us vs Wikipedia's AI, {question} ({len(part):,} edits)",
                f"{pr_auc(junk, ours):.3f} vs {pr_auc(junk, theirs):.3f}, "
                f"lead {low:+.3f} to {high:+.3f}",
            )
        )
        print(*facts[-1], f"junk share {junk.mean():.2f}", sep=" | ", flush=True)
    record("m1-doubts", "uv run python -m trollradar.training.doubts", facts)


if __name__ == "__main__":
    main()
