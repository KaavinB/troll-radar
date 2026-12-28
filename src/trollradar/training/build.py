"""Spark job: replay edit history and write one training row per new-user edit.

Each page's history is replayed in time order through `PageMemory`, and each user's through
`UserMemory`. A row is written from memory before the edit itself is added, and an edit counts
as undone only once it had been undone, so no row can contain anything from its own future.
"""

import argparse
import os
import sys
from collections.abc import Iterator

import pyarrow as pa
from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    FloatType,
    LongType,
    StructField,
    StructType,
)

from trollradar.features import (
    EDIT_FEATURES,
    NEW_USER_MAX_EARLIER_EDITS,
    TAG_FEATURES,
    edit_features,
    tag_features,
)
from trollradar.memory import PAGE_FEATURES, USER_FEATURES, PageMemory, UserMemory
from trollradar.training.download import EDITS_DIR, ROOT

OUT = ROOT / "data" / "training"
JUNK_WITHIN = 48 * 3600
# The live "undone" event arrives a little after the edit that did the undoing.
KNOWN_AFTER = 60

# Needed only for the edits we score. Left empty elsewhere to keep Spark's temporary files small.
ONLY_FOR_SCORING = (
    *("logged_out", "edit_count", "registered_at", "page_created_at", "page_edits"),
    *("size", "diff", "minor", "summary_length", "in_section", *TAG_FEATURES),
)

EDIT, UNDONE = 0, 1  # at the same second, edits are replayed first


def spark_session(cores: int = 6, memory: str = "6g") -> SparkSession:
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName("troll-radar-build")
        .config("spark.driver.memory", memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "96")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "20000")
        .config("spark.io.compression.codec", "zstd")
        .config("spark.local.dir", str(ROOT / "data" / "spark-tmp"))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def with_answers(edits: DataFrame) -> DataFrame:
    """Mark new-user edits and whether someone else undid each of them within 48 hours.

    Edits with a part that was hidden later are remembered but not scored: the history no longer
    shows what they looked like when they were saved.
    """
    earlier_edits = F.coalesce("edit_count", F.lit(1)) - 1
    is_new = (
        ~F.col("is_bot")
        & F.col("user_key").isNotNull()
        & (F.col("logged_out") | (earlier_edits <= NEW_USER_MAX_EARLIER_EDITS))
    )
    edits = edits.withColumn("is_new", is_new)
    undoer = edits.where("is_restore").select(
        F.col("rev_id").alias("undo_id"),
        F.col("user_key").alias("undone_by"),
        F.col("is_cluebot").alias("undone_by_cluebot"),
    )
    by_someone_else = F.col("undone_by").isNotNull() & (F.col("undone_by") != F.col("user_key"))
    in_time = F.col("reverted") & (F.col("reverted_after") <= JUNK_WITHIN)
    return (
        edits.join(undoer, F.col("reverted_by") == F.col("undo_id"), "left")
        .withColumn("junk", F.col("is_new") & in_time & by_someone_else)
        .withColumn("junk", F.coalesce("junk", F.lit(False)))
        .withColumn("undone_by_cluebot", F.col("junk") & F.col("undone_by_cluebot"))
        .withColumn(
            "scored",
            F.col("is_new") & ~F.col("hidden") & (F.coalesce("page_edits", F.lit(1)) > 1),
        )
        .select(
            *("rev_id", "page_id", "user_key", "at", "is_new", "scored"),
            *("junk", "undone_by_cluebot", "reverted_after"),
            *(F.when(F.col("scored"), F.col(name)).alias(name) for name in ONLY_FOR_SCORING),
        )
    )


def timeline(edits: DataFrame) -> DataFrame:
    """Edits plus a separate "it was undone" event at the moment that became known."""
    undone = edits.where("junk").select(
        "page_id",
        "user_key",
        "rev_id",
        (F.col("at") + F.col("reverted_after") + KNOWN_AFTER).alias("at"),
        "reverted_after",
        F.lit(UNDONE).alias("event"),
    )
    return edits.withColumn("event", F.lit(EDIT)).unionByName(undone, allowMissingColumns=True)


def replay_pages(batches: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
    """Expects rows sorted by page, time, event and revision."""
    page_id, page = None, PageMemory()
    for batch in batches:
        revs, rows = [], []
        for e in batch.to_pylist():
            if e["page_id"] != page_id:
                page_id, page = e["page_id"], PageMemory()
            if e["event"] == UNDONE:
                page.saw_undone(e["at"], e["reverted_after"])
                continue
            if e["scored"]:
                revs.append(e["rev_id"])
                rows.append(
                    edit_features(e) + tag_features(e) + page.features(e["at"], e["user_key"])
                )
            page.saw_edit(e["at"], e["user_key"], e["is_new"])
        if revs:
            yield _batch(revs, rows, PAGE_PASS)


def replay_users(batches: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
    """Expects rows sorted by user, time, event and revision."""
    user_key, user = None, UserMemory()
    for batch in batches:
        revs, rows = [], []
        columns = (batch[name].to_pylist() for name in ("user_key", "at", "event", "rev_id"))
        for key, at, event, rev_id in zip(*columns, strict=True):
            if key != user_key:
                user_key, user = key, UserMemory()
            if event == UNDONE:
                user.saw_undone(at)
                continue
            revs.append(rev_id)
            rows.append(user.features(at))
            user.saw_edit(at)
        if revs:
            yield _batch(revs, rows, USER_FEATURES)


PAGE_PASS = (*EDIT_FEATURES, *TAG_FEATURES, *PAGE_FEATURES)


def _batch(revs: list[int], rows: list[tuple], names: tuple[str, ...]) -> pa.RecordBatch:
    columns = [pa.array(column, type=pa.float32()) for column in zip(*rows, strict=True)]
    return pa.RecordBatch.from_arrays(
        [pa.array(revs, type=pa.int64()), *columns], names=["rev_id", *names]
    )


def _schema(names: tuple[str, ...]) -> StructType:
    fields = [StructField("rev_id", LongType())]
    return StructType(fields + [StructField(name, FloatType()) for name in names])


def build(edits: DataFrame) -> DataFrame:
    edits = with_answers(edits)
    events = timeline(edits).persist(StorageLevel.DISK_ONLY)
    order = ("at", "event", "rev_id")

    touched = events.where("is_new").select("page_id").distinct()
    pages = (
        events.join(touched, "page_id", "left_semi")
        .repartition("page_id")
        .sortWithinPartitions("page_id", *order)
        .mapInArrow(replay_pages, _schema(PAGE_PASS))
    )
    users = (
        events.where(F.col("is_new") | (F.col("event") == UNDONE))
        .select("user_key", *order)
        .repartition("user_key")
        .sortWithinPartitions("user_key", *order)
        .mapInArrow(replay_users, _schema(USER_FEATURES))
    )
    answers = events.where("scored").select(
        "rev_id",
        "page_id",
        "at",
        "junk",
        "undone_by_cluebot",
        F.when(F.col("junk"), F.col("reverted_after")).alias("seconds_up"),
        F.date_format(F.timestamp_seconds("at"), "yyyy-MM").alias("month"),
    )
    return answers.join(pages, "rev_id").join(users, "rev_id")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    spark = spark_session()
    rows = build(spark.read.parquet(str(EDITS_DIR / "*.parquet")))
    rows.repartition("month").write.mode("overwrite").partitionBy("month").parquet(str(OUT))
    spark.read.parquet(str(OUT)).groupBy("month").agg(
        F.count("*").alias("edits"), F.avg(F.col("junk").cast("int")).alias("junk_share")
    ).orderBy("month").show(50)
    spark.stop()


if __name__ == "__main__":
    main()
