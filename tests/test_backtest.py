import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from trollradar.training import backtest, model
from trollradar.training.download import SCHEMA

DAY = 24 * 3600
EXPERT = {"logged_out": False, "edit_count": 5000}


def test_training_must_stop_two_days_before_scoring_starts():
    scored = pd.DataFrame({"at": [10 * DAY]})

    model.check_answers_known(pd.DataFrame({"at": [8 * DAY]}), scored)
    with pytest.raises(ValueError, match="too close"):
        model.check_answers_known(pd.DataFrame({"at": [8 * DAY + 1]}), scored)


def test_an_undo_stands_unless_an_experienced_editor_reverses_it(edit, tmp_path):
    def undone_edit(rev_id, reversed_by=None):
        """A new user's edit, the bot's undo, and optionally someone reversing the undo."""
        page = {"page": rev_id}
        bot_edit = {"user": 9, "is_cluebot": True, "is_bot": True, **EXPERT, **page}
        rows = [edit(rev_id, 0, undone_by=rev_id + 1, undone_after=0.1, **page)]
        if reversed_by is None:
            return [*rows, edit(rev_id + 1, 0.1, **bot_edit)]
        return [
            *rows,
            edit(rev_id + 1, 0.1, undone_by=rev_id + 2, undone_after=1, **bot_edit),
            edit(rev_id + 2, 1.1, user=5, **reversed_by, **page),
        ]

    history = undone_edit(10) + undone_edit(20, {}) + undone_edit(30, EXPERT)
    path = tmp_path / "edits.parquet"
    pq.write_table(pa.Table.from_pylist(history, schema=SCHEMA), path)

    fates = backtest.undo_fates(str(path)).set_index("rev_id")

    assert fates.loc[[10, 20, 30], "undo_stood"].tolist() == [True, True, False]
    assert fates.loc[[10, 20, 30], "by_cluebot"].all()
