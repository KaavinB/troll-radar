import pytest

from trollradar.training.build import spark_session
from trollradar.training.download import SCHEMA

START = 1_790_000_000  # a fixed moment in September 2026
HOUR = 3600


@pytest.fixture(scope="session")
def spark():
    session = spark_session(cores=2, memory="1g")
    # Spark's defaults suit big data; on a few rows, compiling the query takes most of the time.
    session.conf.set("spark.sql.shuffle.partitions", "2")
    session.conf.set("spark.sql.codegen.wholeStage", "false")
    session.conf.set("spark.sql.adaptive.enabled", "false")
    yield session
    session.stop()


@pytest.fixture
def edit():
    """Build one saved edit: by default, a logged-out user's plain edit to an old page."""

    def make(rev_id, hours, page=1, user=100, undone_by=None, undone_after=None, **changes):
        row = dict.fromkeys(SCHEMA.names, False) | {
            "rev_id": rev_id,
            "at": START + int(hours * HOUR),
            "page_id": page,
            "user_key": user,
            "logged_out": True,
            "edit_count": None,
            "registered_at": None,
            "page_created_at": START - 1000 * HOUR,
            "page_edits": 50,
            "size": 1000,
            "diff": 20,
            "summary_length": 0,
            "reverted": undone_by is not None,
            "reverted_by": undone_by,
            "reverted_after": None if undone_after is None else int(undone_after * HOUR),
        }
        return row | changes

    return make
