# Troll Radar: system design

Troll Radar reads every edit to English Wikipedia as it is saved, picks out the ones made by new
editors, and predicts the chance that someone else will undo each one within 48 hours. Risky
edits on widely read pages go to the top of a public queue. Two days later the system checks
what really happened and grades itself.

Measured numbers come from [FACTS.md](../FACTS.md), and terms such as "new user" are defined in
[definitions.md](definitions.md). In the code and the database, an edit that someone else undid
within 48 hours is called `junk`. Some of those edits are honest mistakes.

## 1. Overview

![Troll Radar System Architecture](architecture.svg)

The numbers match the six badges in the diagram and the walkthrough in [README.md](../README.md).

1. **Ingest.** The [ingestor](../src/trollradar/live/ingestor.py) holds one server-sent events
   (SSE) connection to Wikimedia for three streams: `revision-create` (the edit), `recentchange`
   (its size change) and `revision-tags-change` (its tags, and later the tag saying it was
   reverted). Because the three streams arrive in any order, each edit waits 2.5 seconds before
   being deduplicated by `rev_id`, stripped of usernames and summaries (keeping only a hash and
   summary length), and published to Redpanda keyed by `page_id`. It also keeps a 24-hour tape on
   disk for replay.
2. **Score and store.** The [scorer](../src/trollradar/live/scorer.py) consumes `wiki.edits` in
   order, reads page and editor memory from Redis, runs XGBoost on 36 features with TreeSHAP for
   the one-sentence reason, and inserts one immutable row into `predictions` in PostgreSQL. Only
   after that insert succeeds does it run a single atomic Redis Lua script to add the edit to
   memory.
3. **Label after 48 hours.** The [answer checker](../src/trollradar/live/checker.py) consumes
   `wiki.edits` and `wiki.reverts` in its own consumer group. When an edit is tagged reverted, it
   matches SHA1 fingerprints (in its own cache first, falling back to the MediaWiki Action API) to
   find who undid it and when, drops self-reverts and late undos, and writes `outcomes` to
   PostgreSQL. Edits still standing after 48 hours settle as not undone. It also queries
   Wikimedia's Lift Wing AI and stores `rival_predictions`.
4. **Feed back.** Each confirmed undo is published to `wiki.undone` on Redpanda and consumed by the
   scorer, which updates page and editor memory once so later edits see it.
5. **Train offline.** A batch [PySpark job](../src/trollradar/training/build.py) replays 15 months
   of public edit history in time order using the same `memory.py` and `features.py`. XGBoost
   trains on those rows and writes `model.json`, which the scorer loads from a read-only mount.
6. **Serve and monitor.** The [FastAPI web app](../src/trollradar/web/app.py) only reads
   PostgreSQL and returns an explicit whitelist of fields (never editor hashes). Caddy puts HTTPS
   in front of it and blocks `/metrics`. Prometheus scrapes five services on the private Docker
   network, and Grafana stays on `127.0.0.1` behind an SSH tunnel.

## 2. Requirements

### Functional

| The system must | How it does |
|---|---|
| Score new-editor edits live | Logged-out editors, and accounts with 100 or fewer earlier edits. Bots and page creations are skipped. |
| Put the edits most people will see first | Queue order is risk × the page's average daily views over the last 7 days (`expected_views_at_risk`). |
| Learn the true answer later | Undone by someone else within 48 hours, or not. Self-reverts do not count. |
| Compare with the strongest free rival | Wikimedia's `revertrisk-multilingual` scores the same live edits, and both are graded on the same answers. |
| Replay past data | A tape or a history file goes through the same topics in the same order every time. |

Out of scope: the system never edits Wikipedia. It only ranks edits for people to look at.

### Non-functional

| Goal | Design choice |
|---|---|
| A score within seconds of the save | One pass per edit, with memory in Redis. The 2.5-second merge window is a deliberate cost: it lets tags arrive, and without tags the September score falls from 0.6187 to 0.6032. Every row stores its own `latency_ms`. |
| No look-ahead | Memory is read before the edit is added. An undo counts only after it happened. |
| Survive a killed process | No lost or repeated rows, checked by a drill that sends `SIGKILL`. |
| No personal data stored | No usernames, IP addresses, summaries or edit text on disk. The public API also leaves out the editor hash. |
| $0 a month | Ten containers on one [Oracle Always Free VM](deploy-oracle-free.md). |

Live latency and live accuracy are not in `FACTS.md` yet. They come from
`python -m trollradar.live.report_live` after the deployed run.

## 3. Scale and back-of-the-envelope numbers

| Quantity | Value | Source |
|---|---|---|
| Article edits in one day (2026-10-01) | 111,760 | replay drill |
| Reverts in that day's replay | 7,161 | replay drill |
| New-user edits scored that day | 20,270 | replay drill |
| New-user edits in the test month (1 to 28 October) | 546,690 | backtest |
| Rows the model was trained on | 6,328,823 | tuning run |
| Scorer throughput | 501.7 edits/s | replay drill |
| Checker throughput | 1,305.1 events/s | replay drill |
| One full day through every stage | 315.093 s, or 274.2× real time | replay drill |

**What this means for the design:**

- 111,760 edits a day is about 1.3 edits per second. A single partition and a single scorer are
  enough, and splitting the work would only add ordering problems.
- About 18% of edits (20,270 of 111,760) need a prediction. The rest still update page memory.
- 274.2× is the whole pipeline with its stages run one after another. The scorer is the slowest
  stage at 222.747 of the 315.093 seconds. On its own, 501.7 edits/s is about 388 times the
  average arrival rate.
- The drill turned off calls to Wikimedia's APIs, so these are limits of our own code. Live, the
  Lift Wing client is held to 2 calls per second. New-user edits arrive at about 0.23 per second.

**Training data.** The 15 monthly dumps cover August 2025 to October 2026. The first three months
only warm up page and editor memory. From the remaining twelve months, the model trains on
6,328,823 new-user edits (1 November 2025 to 29 August 2026), tunes on 555,747 September edits,
and is tested once on 546,690 October edits.

**Memory.** Container memory limits in [docker-compose.prod.yml](../docker-compose.prod.yml) add up
to 8.4 GiB across all ten containers, leaving headroom inside the 12 GB Oracle Always Free ARM64
VM.

## 4. Core entities and storage

### PostgreSQL: the lasting record

Defined in [schema.sql](../sql/schema.sql).

| Table | Key | Holds | Changes after insert |
|---|---|---|---|
| `predictions` | `rev_id` | Risk, flag, reason, top factors, the 36 feature values, views at risk, latency | Never. Triggers reject `UPDATE`, `DELETE` and `TRUNCATE`. |
| `outcomes` | `rev_id` | Undone or not, when, by ClueBot NG or not, whether the undo stood, where the label came from | Only `undo_stood`, if an experienced editor reverses the undo within 48 hours |
| `rival_predictions` | `rev_id`, `model_name` | Wikipedia's AI score and the HTTP status | Never updated by the code |
| `seen_revisions` | `rev_id` | Page, editor hash, time and SHA1 of recent edits, used to find who undid what | Rows older than 72 hours are deleted |

### Redis: what scoring needs right now

Every key starts with `tr:`. The code is in [store.py](../src/trollradar/live/store.py).

| Key | Type | Holds | Expires after |
|---|---|---|---|
| `page:{page_id}` | hash | 10 fading counts, last editor, last edit and last undo | 180 days |
| `user:{user_key}` | hash | 4 fading counts, last edit | 180 days |
| `applied:edit:{rev_id}` | string | Marker: this edit is already in memory | 7 days |
| `applied:undo:{rev_id}` | string | Marker: this undo is already in memory | 7 days |
| `page_revisions:{page_id}` | sorted set | The page's 30 newest revisions, with SHA1 | 72 hours |
| `pending_revert:{rev_id}` | string | A revert that arrived before its edit | 1 hour |
| `rev_size:{rev_id}` | string | Article size, to work out a missing size change | 1 day |
| `pageviews:{title}` | string | Average daily views | 1 day |

A *fading count* halves after a fixed time. With a 7-day half-life, an undo from last week counts
as half an undo today. That takes one number per count instead of a list of past edits.

### Redpanda: the log between services

Each topic has 1 partition, keeps 24 hours and is keyed by `page_id`.

| Topic | Written by | Read by |
|---|---|---|
| `wiki.edits` | Ingestor or replay | Scorer and checker, in separate consumer groups |
| `wiki.reverts` | Ingestor or replay | Checker |
| `wiki.undone` | Checker | Scorer |

### Why these tools

- **Redpanda with one partition.** Fading counts need events in time order, and one partition
  gives that for free. Redpanda speaks the Kafka protocol and runs as a single container. The
  log also lets a restarted service pick up where the last one stopped.
- **Redis with a Lua script, not SQL windows.** Counting "undone in the last 90 days" in SQL
  means scanning past edits for every new one. Here it is one hash read. Redis runs a Lua script
  as one uninterrupted step, so the marker and the counts change together or not at all.
- **PostgreSQL with triggers.** A prediction is evidence of what the model said at the time. If
  the application had a bug that tried to rewrite one, the database would refuse.
- **Spark for training, plain Python for live.** Training replays 15 months of article edits in one
  batch pass, which suits Spark. Live traffic is about 1.3 edits per second, so Spark Streaming
  would add a second engine to run with no speed to gain. Both sides import the same Python
  classes.

## 5. Deep dives

### Deep dive 1: no look-ahead, and the same features in training and live

**The problem.** A model can look great in testing and fail live for two reasons. Its training
rows may contain something nobody knew at the time, or the live code may compute a feature
slightly differently from the training code.

**One implementation.** [memory.py](../src/trollradar/memory.py) and
[features.py](../src/trollradar/features.py) are plain Python with no Spark or Redis in them.
Spark sorts each page's history by time and runs it through `PageMemory`, and each editor's
through `UserMemory`. The live scorer loads the same objects from Redis. Only the update is
written twice, because the Redis script has to do the fading itself. Its test compares the two.

**Order of events.** In both places the features are read first and the edit is added second. An
undo is a separate event with its own time. In training it becomes known 60 seconds after the
undoing edit, to match the live delay.

**Late undos.** Live, an undo can arrive after newer edits were already counted. Fading counts
cannot run backwards, so the scorer applies it at the latest time that memory has seen.

**The 48-hour gap.** An answer takes 48 hours to settle, so each data split ends at least two
days before the next begins. `check_answers_known` in
[model.py](../src/trollradar/training/model.py) stops training if it does not.

**A bug this caught.** The live stream's `user_edit_count` counts the editor's edits *before*
this one. The history file's count *includes* this one. Used as it was, every live edit count
would have been one lower than in training. The parser now adds one, and
[test_live_schema.py](../tests/test_live_schema.py) holds it there.

**Evidence:**

- Automated tests in [test_build.py](../tests/test_build.py),
  [test_backtest.py](../tests/test_backtest.py) and
  [test_live_pipeline.py](../tests/test_live_pipeline.py) enforce zero look-ahead: undos are unseen
  until after they happen, an edit never counts itself, hidden edits are skipped, and splits
  without a 48-hour gap fail `check_answers_known`.
- [test_live_pipeline.py](../tests/test_live_pipeline.py) runs one small history through the real
  Spark job and the live scorer. All 36 features must match to a relative error of `1e-6`.

The code defines 38 features and the model uses 36. Page age and page edit count were dropped
because they added only 0.004 to the September score (0.6187 against 0.6147), and keeping them
would mean storing both for every article.

### Deep dive 2: answers that arrive late, and the self-revert trap

**The problem.** Wikipedia adds the tag `mw-reverted` when an edit is undone, which looks like a
ready-made answer. It is not. It also fires when people undo their own edits, and on undos after
48 hours.

We compared it with the history's own answer on 1,986 random past edits, plus 200 self-reverted
ones:

| Rule | Precision | Recall | Agreement |
|---|---|---|---|
| `mw-reverted` alone | 84.3% | 97.1% | 95.6% |
| Tag, plus undone by someone else within 48 hours | 100.0% | 97.1% | 99.4% |

The tag was on 94.0% of the self-reverted edits. After the second rule, 0.5% were still counted.
Recall does not move, because the tag is what starts the check. An undo that Wikipedia never tags
is never seen.

**Finding who undid it.** SHA1 is a fingerprint of the page text. The undo is the first later
version whose fingerprint equals one from before the edit. The checker looks in its own records
first and asks the MediaWiki Action API only when those cannot tell. The check above used the API.

**ClueBot NG.** Its undos are marked, and `undo_stood` turns false if an experienced editor puts
the edit back within 48 hours. That lets the bot be graded on whether it was right.

**Do not grade early.** Undone edits get their answer in minutes, while good edits wait two days.
Typical flagged junk in the backtest stayed up 3.5 minutes. Grading everything that has an answer
right now would make the share of undone edits look far too high. The scoreboard and the
monitoring only grade edits whose 48 hours are over. Settling follows event time instead of the
wall clock, and waits 10 extra minutes for late reverts.

### Deep dive 3: crash recovery and exactly-once effects

**The problem.** A process can die between any two lines. Redpanda then delivers the last message
again. Handling it twice must not store two predictions or count one edit twice.

We do not try for exactly-once *delivery*. We take at-least-once delivery and make each write safe
to repeat.

```mermaid
sequenceDiagram
    participant K as Redpanda
    participant S as Scorer
    participant R as Redis
    participant P as PostgreSQL
    participant C as Checker

    K->>S: wiki.edits (offset not committed yet)
    S->>R: Is applied:edit:{rev_id} set?
    S->>R: Read page and user memory
    S->>S: Score with XGBoost and TreeSHAP
    S->>P: INSERT prediction ON CONFLICT DO NOTHING
    Note over S,P: Crash here: the first prediction is kept
    S->>R: Lua: SET NX EX marker, then update counts
    Note over S,R: Crash here: the marker blocks a second count
    S->>K: Commit offset (synchronous)

    K->>C: wiki.reverts arrives before its edit
    C->>R: SET pending_revert:{rev_id}, 1 hour
    C->>K: Commit offset
    K->>C: The matching wiki.edits arrives
    C->>R: GET pending_revert:{rev_id}
    C->>P: INSERT outcome ON CONFLICT DO NOTHING
    C->>K: Send & flush wiki.undone
    C->>R: DEL pending_revert:{rev_id}
    C->>K: Commit offset
    K->>S: wiki.undone, applied once by its own marker
```

**Why PostgreSQL comes before Redis.** Suppose Redis came first and the process died in between.
The marker would say "done", so the edit would be skipped on the retry and its prediction lost.
In the order above, the retry reads the same memory, the insert does nothing, and memory is
updated once.

| The process dies | What the retry does |
|---|---|
| Before the insert | Scores the edit again. Nothing had been saved. |
| After the insert, before Redis | Keeps the first prediction and updates memory once. |
| After Redis, before the commit | Finds the marker and moves on. |
| After the outcome is stored, before `wiki.undone` is flushed | Keeps the outcome, resends `wiki.undone` (scorer deduplicates it), then deletes the pending key. |

**Reverts that arrive early.** Order holds inside a topic but not across two topics, so a revert
can reach the checker before its edit. Keeping it only in the process would lose it in a crash,
since its offset is committed. It goes to Redis instead; when the edit arrives, the checker reads
it with `GET`, writes the outcome to PostgreSQL, flushes `wiki.undone` to Redpanda, and only then
deletes `pending_revert:{rev_id}` with `DEL`. Regression tests in
[test_live_pipeline.py](../tests/test_live_pipeline.py) verify recovery after a crash before either
the PostgreSQL insert or the Redpanda send.

**Drill result.** [drills.py](../src/trollradar/live/drills.py) replays the same 4,000 edits twice
and kills the checker, then the scorer, during the second run:

| | Checker | Scorer |
|---|---|---|
| Killed after | 1,005 edits indexed | 150 predictions stored |
| Seconds from `SIGKILL` to caught up | 12.41 | 14.99 |

The clean run had 602 predictions and 95 outcomes. The crash run lost 0 predictions, duplicated 0
and had 0 different outcomes.

**Why recovery takes about that long.** A killed process cannot say goodbye, so Redpanda keeps
its partition reserved until the session times out. The default is 45 seconds. We set
`session.timeout.ms=10000`, so at most about 10 seconds of each time above is that wait, instead
of up to 45.

### Deep dive 4: replay, throughput and production security

**Replay uses the real path.** [replay.py](../src/trollradar/live/replay.py) publishes through the
same `KafkaPublisher` as the live ingestor, into the same topics. The scorer cannot tell the
difference. That gives a load test, a crash test and a demo without waiting for live traffic.
Drills run on temporary topics, a temporary PostgreSQL schema and a spare Redis database, so live
data is untouched.

| Stage | Seconds for one day | Rate |
|---|---|---|
| Producer | 1.223 | 97,237.1 events/s |
| Checker | 91.122 | 1,305.1 events/s |
| Scorer | 222.747 | 501.7 edits/s |

**Failure handling.** A failed pageview or size lookup leaves that field empty and the edit is
still scored. If Lift Wing gives no answer, the empty result is stored and the checker carries on.
Every container restarts if its process exits, and all but Caddy have a health check.

**Who can reach what.** From
[docker-compose.prod.yml](../docker-compose.prod.yml) and the
[Caddyfile](../deploy/Caddyfile):

| Service | Reachable from |
|---|---|
| Caddy `:80`, `:443` | The internet. Certificates come from Let's Encrypt. `/metrics` answers `403`. |
| Grafana `:3000`, Prometheus `:9090` | `127.0.0.1` on the VM only, through an SSH tunnel |
| Web, ingestor, scorer, checker, Redpanda, Redis, PostgreSQL | The private Docker network only |

Prometheus scrapes five targets on the private network every 15 seconds: Redpanda, ingestor,
scorer, checker and web. Grafana shows them on one 10-panel dashboard. The deploy script creates
random database and Grafana passwords on the VM, and Compose refuses to start without them.

**What the public API returns.** [queries.py](../src/trollradar/web/queries.py) copies an explicit
list of fields. The editor hash and the person who did the undoing are never selected, so a new
column cannot leak by accident.

## 6. Known trade-offs and how it would scale

**One partition means one scorer.** At about 1.3 edits per second there is plenty of room. To go
further, partition by `page_id`, which the messages are already keyed by. Page memory would then
stay on one worker. Editor memory would not, because one editor touches many pages. The fix is a
second step keyed by `user_key` that looks up editor features before scoring. The Lua script
would also need splitting, because it updates a page key and a user key together and Redis
Cluster may put those on different machines.

**New faces are the weak spot.** On editors we had not seen before (3,229 edits), Wikipedia's AI
ranks better: 0.657 against our 0.620. On editors we had seen (8,705 edits), we lead 0.608 to
0.409. We never read the text of an edit, so with no history there is little to go on. The next
step is to add text features, or to use the rival's score as an input for unseen editors.

**A fresh deployment starts with empty memory.** Training had three months of warm-up. The live
system has no loading step, so its first weeks run with less history than the backtest had.

**One database connection in the web app.** All requests share one PostgreSQL connection and take
turns. If it drops, `/api/health` answers `503` until the container is restarted. A connection
pool fixes both. The scoreboard also reads every settled row on each request, so it needs a cache
or a summary table as data grows.

**Drills check rows, not exact risks.** The scorer reads two topics, and the order between them
can differ from run to run. An undo may land just before or just after an edit, which moves that
edit's risk slightly.

**The drill kills processes, not the machine.** Redis writes its log to disk about once a second,
so a power cut could lose the last second of memory. PostgreSQL would keep its rows.

**Editor hashes can be matched.** The hash has no secret key. Someone holding the database could
hash a known username and look for it. The public API never returns the hash. A secret key would
fix it, and training and live would have to share that key.
