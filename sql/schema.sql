-- Safe to run again on an existing database.

CREATE TABLE IF NOT EXISTS predictions (
    rev_id BIGINT PRIMARY KEY,
    page_id BIGINT NOT NULL,
    page_title TEXT NOT NULL,
    user_key BIGINT NOT NULL,
    edit_at BIGINT NOT NULL,
    predicted_at DOUBLE PRECISION NOT NULL,
    latency_ms BIGINT NOT NULL,
    risk DOUBLE PRECISION NOT NULL CHECK (risk >= 0.0 AND risk <= 1.0),
    flagged BOOLEAN NOT NULL,
    reason TEXT NOT NULL,
    top_factors JSONB NOT NULL,
    daily_views DOUBLE PRECISION,
    expected_views_at_risk DOUBLE PRECISION,
    model_version TEXT NOT NULL,
    features JSONB NOT NULL
);

-- A prediction is evidence of what the model said at the time, so it is never changed.
CREATE OR REPLACE FUNCTION prevent_prediction_mutation() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'predictions table is append-only';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS predictions_append_only ON predictions;
CREATE TRIGGER predictions_append_only
    BEFORE UPDATE OR DELETE ON predictions
    FOR EACH ROW EXECUTE FUNCTION prevent_prediction_mutation();

DROP TRIGGER IF EXISTS predictions_no_truncate ON predictions;
CREATE TRIGGER predictions_no_truncate
    BEFORE TRUNCATE ON predictions
    FOR EACH STATEMENT EXECUTE FUNCTION prevent_prediction_mutation();

CREATE INDEX IF NOT EXISTS idx_predictions_edit_at ON predictions (edit_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_queue
    ON predictions (flagged, expected_views_at_risk DESC NULLS LAST, edit_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_page_at ON predictions (page_id, edit_at DESC);

CREATE TABLE IF NOT EXISTS outcomes (
    rev_id BIGINT PRIMARY KEY,
    settled_at DOUBLE PRECISION NOT NULL,
    junk BOOLEAN NOT NULL,
    reverted_at BIGINT,
    seconds_up INTEGER,
    undone_by_user_key BIGINT,
    undone_by_cluebot BOOLEAN NOT NULL DEFAULT FALSE,
    undo_rev_id BIGINT,
    undo_stood BOOLEAN,
    label_source TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_outcomes_settled_at ON outcomes (settled_at DESC);
CREATE INDEX IF NOT EXISTS idx_outcomes_undo_rev_id
    ON outcomes (undo_rev_id) WHERE undo_rev_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS rival_predictions (
    rev_id BIGINT NOT NULL,
    model_name TEXT NOT NULL,
    scored_at DOUBLE PRECISION NOT NULL,
    risk DOUBLE PRECISION,
    status_code INTEGER NOT NULL,
    PRIMARY KEY (rev_id, model_name)
);

-- Recent article edits, kept to find who an undo restored. Never holds usernames or comments.
CREATE TABLE IF NOT EXISTS seen_revisions (
    rev_id BIGINT PRIMARY KEY,
    page_id BIGINT NOT NULL,
    user_key BIGINT,
    edit_at BIGINT NOT NULL,
    rev_sha1 TEXT,
    is_new BOOLEAN NOT NULL,
    is_bot BOOLEAN NOT NULL,
    is_cluebot BOOLEAN NOT NULL,
    is_restore BOOLEAN NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_seen_revisions_page_at ON seen_revisions (page_id, edit_at DESC);
