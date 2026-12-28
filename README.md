# Troll Radar

**Live site:** <https://147.224.170.165.sslip.io>

Troll Radar watches new-user edits on English Wikipedia as they are saved and, within seconds,
predicts the risk that someone else will undo each one within 48 hours, using page and editor
history without reading the edit's text. It orders flagged edits by how many readers are likely to
see them, and grades its live answers side by side with Wikipedia's own AI.

**Junk** means one thing here: a new-user edit that someone else undid within 48 hours. That
includes honest mistakes, so it says nothing about the editor's intent. A new user is logged out or
has 100 or fewer earlier edits ([definitions](docs/definitions.md)). **Wikipedia's AI** is
Wikimedia's [`revertrisk-multilingual`][model-card] model.

Every measured number below comes from [FACTS.md](FACTS.md), which lists the command that
reproduces it and the date it was measured. Time windows, ports and versions come from the code.

## Headline results

| Test | Result |
|---|---|
| **Ranking against Wikipedia's AI**<br>11,934 random edits from October 2026 | PR-AUC **0.619 vs 0.519**<br>Lead +0.099 (95% interval +0.078 to +0.121), ahead in all 4 weeks |
| **False alarms when catching 50% of junk**<br>Same edits | **752 vs 1,378**, or 45.4% fewer: (1,378 - 752) / 1,378<br>61.5% vs 46.5% of flags were right |
| **Live label check**<br>1,986 random October edits, plus 200 that their own author undid | **99.4% agreement** with the edit history (100.0% precision, 97.1% recall)<br>Self-reverts carrying Wikipedia's raw `mw-reverted` tag: 94.0%. Still labelled junk after checking who did the undo: 0.5% |
| **Crash recovery**<br>`SIGKILL` partway through 4,000 edits | Caught up in **12.41 s** (checker) and **14.99 s** (scorer)<br>0 predictions lost, 0 duplicated, 0 outcomes changed |
| **Full-day replay**<br>2026-10-01: 111,760 article edits and 7,161 reverts | **315.1 s** end to end, 274.2× real time<br>Scorer 501.7 edits/s, checker 1,305 events/s, producer 97,237 events/s |

All of these use past data. Live accuracy is [not measured yet](#live-production-run-not-measured-yet).

PR-AUC scores how well the riskiest edits are ranked first, from 0 to 1. A random order scores about
the share of junk, which is 0.201 here. The lead is computed before rounding, so it differs slightly
from subtracting the two rounded scores.

## System architecture

![Troll Radar System Architecture](docs/architecture.svg)

**Hot path**

1. The ingestor reads three Wikimedia event streams: new revisions, size changes and tag changes. It
   waits 2.5 seconds so all three can arrive, then publishes one event per edit to Redpanda.
   Usernames are hashed and summaries are reduced to a length before anything is published.
2. The scorer reads what Redis remembers about the page and the editor, runs the XGBoost model, and
   writes the risk and a one-sentence reason to PostgreSQL. Only then does it add the edit to memory,
   so a score never includes the edit itself. Average daily page views times risk gives the queue
   order.

**Delayed labels and feedback**

3. When Wikipedia tags an edit as reverted, the checker finds who undid it and when. It drops
   self-reverts and undos after 48 hours, and stores the rest as junk. Edits that stand for 48 hours
   are settled as not junk. The checker also asks Wikipedia's AI to score the same edits, so both
   can be graded on the same answers.
4. Each confirmed undo goes back through Redpanda to the scorer, which updates its page and editor
   memory for later edits.

**Offline training**

5. A batch Spark job replays the public edit history in time order and writes down what was known
   just before each new-user edit. XGBoost trains on those rows, and the scorer loads the resulting
   `model.json`.

**Public edge and private monitoring**

6. Caddy serves the FastAPI web app over HTTPS and blocks `/metrics`. The app shows live rows from
   PostgreSQL next to the recorded backtest, and has no endpoint that writes. Prometheus and Grafana
   listen on the VM's loopback address and are reached through an SSH tunnel.

| Decision | Why | What it costs |
|---|---|---|
| Redpanda with one partition per topic | Page and editor memory depend on order. One partition keeps each topic in a single order, like the training replay. | One active consumer per stage. The replay ran at 274.2× real time, so one is enough for this wiki. |
| Fading counters in Redis, updated by one Lua script | Counts halve over time, so a page needs a few numbers instead of a list of past edits. The script marks an event as applied and updates both memories in one atomic step, so an event delivered twice counts once. | The fading formula exists in Lua and in Python. A test checks that they agree. |
| PostgreSQL triggers that reject changes to predictions | `UPDATE`, `DELETE` and `TRUNCATE` all raise an error, so a prediction cannot be edited once its answer is known. | The table only grows. |
| Batch Spark for training and a Python checker for live labels, with no Spark Streaming | Training reads months of history at once, which suits Spark. A live label is one small lookup, up to 48 hours late, and a plain consumer does that without a cluster running all day. | Two code paths. They share [memory.py](src/trollradar/memory.py), and a test checks that the live scorer builds the same inputs as the Spark job. |

A consumer commits its place in the stream only after its writes finish. If it dies in between, the
event is delivered again, the first prediction is kept, and memory still counts the edit once.

[docs/architecture.md](docs/architecture.md) goes deeper: requirements, capacity math, the
write-ordering sequence diagram and scaling trade-offs.

## Evaluation

### October 2026 backtest (past data)

The model trained on 6,328,823 edits. Every choice was made on September 2026, then frozen, and
October was scored once. The rules were [written down first](docs/definitions.md). Both systems
ranked the same 11,934 random edits.

| PR-AUC | Week 1 | Week 2 | Week 3 | Week 4 | All |
|---|---|---|---|---|---|
| Troll Radar | 0.601 | 0.643 | 0.608 | 0.626 | **0.619** |
| Wikipedia's AI | 0.510 | 0.537 | 0.505 | 0.526 | 0.519 |

| Junk caught | Flags that were right, Troll Radar vs Wikipedia's AI | False alarms, Troll Radar vs Wikipedia's AI |
|---|---|---|
| 25% | 79.7% vs 71.2% | 153 vs 243 |
| 50% | 61.5% vs 46.5% | 752 vs 1,378 |
| 75% | 44.2% vs 31.4% | 2,274 vs 3,932 |

On all 546,690 new-user edits in the test month, PR-AUC was 0.625. At the cut-off frozen in
September (0.381), 62.3% of flags were right and they caught 49.8% of the junk.

**Why it wins.** Wikipedia's AI works from the edit's content plus some editor and page details.
Troll Radar remembers how often this page's new-user edits, and this editor's earlier ones, got
undone. Taking inputs away on September shows how much that memory is worth:

| Inputs | September PR-AUC | Change |
|---|---|---|
| Everything | 0.6187 | |
| Without editor memory | 0.5907 | -0.028 |
| Without page memory | 0.5722 | -0.047 |
| Only the edit itself | 0.4951 | -0.124 |

Changes are rounded to three decimals. These runs compare options against each other. The frozen
model has deeper trees and two fewer inputs, and scored 0.618 on the same month.

**Against ClueBot NG**, the bot that undoes edits by itself: 96.7% of its flags were right, against
93.5% of ours at the same number of flags. It undid 5.2% of all junk.

**Calibration.** The predicted risks can be read as percentages. Edits given 4% risk were junk 5% of
the time, 45% risk came out at 45%, and 94% risk at 96%. All ten risk bands were within 2 points.

[docs/m1-notes.md](docs/m1-notes.md) explains the backtest in more detail.

### Live label parity (past edits, live rules)

Training labels come from the finished edit history. Live labels have to be worked out from
Wikipedia's `mw-reverted` tag, which also covers people undoing their own edits and undos after 48
hours. This check applied both live rules to October edits and compared them with the history.

| Live rule | Precision | Recall | Agreement | Self-reverts labelled junk |
|---|---|---|---|---|
| Raw `mw-reverted` tag | 84.3% | 97.1% | 95.6% | 94.0% |
| Tag, undone by someone else, within 48 hours | 100.0% | 97.1% | 99.4% | 0.5% |

The four edit tags the model uses as inputs also matched the history, on 99.8% to 100.0% of edits.
The check read the tags through Wikipedia's API after the fact, not from the live stream.

### Reliability and replay drills (past data)

```bash
uv run python -m trollradar.live.drills
```

The crash drill runs 4,000 edits cleanly, then runs them again and kills the checker and the scorer
partway through. Both runs must end with the same predictions and the same outcomes.

| Crash drill | Checker | Scorer |
|---|---|---|
| Progress when killed | 1,005 edits indexed | 150 of 602 predictions stored |
| `SIGKILL` to caught up | 12.41 s | 14.99 s |

Lost predictions: 0. Duplicates: 0. Outcomes that differ from the clean run: 0. The recovery times
include waiting for Redpanda to notice that the old consumer is gone.

| Replay of 2026-10-01 | Seconds | Rate |
|---|---|---|
| Producer | 1.223 | 97,237 events/s |
| Checker | 91.122 | 1,305 events/s |
| Scorer | 222.747 | 501.7 edits/s |
| End to end | 315.1 | 274.2× real time |

The scorer reads every edit to keep its memory current, and scores only the new-user ones: 20,270
of the 111,760. The stages ran one after another, so the total is their sum.

### Live production run (not measured yet)

The 10-container production stack is running live at <https://147.224.170.165.sslip.io> on Oracle
Cloud, scoring English Wikipedia edits in real time and collecting 48-hour outcomes. No live
accuracy number is in this README yet because the 14-day collection window is still in progress.

Once 14 or more days have settled, this command grades every edit whose 48 hours are over and
writes `facts/m4-live.json` (see [docs/deploy-oracle-free.md](docs/deploy-oracle-free.md)):

```bash
uv run python -m trollradar.live.report_live
```

Those results will get their own section in `FACTS.md`, separate from the backtest.

## Limitations and where it loses

- **Editors it has not seen before.** Wikipedia's AI wins here, 0.657 vs 0.620 on 3,229 edits. With
  no history to remember, reading the text helps more. On editors with history, Troll Radar leads
  0.608 vs 0.409.
- **Junk includes honest mistakes.** An experienced editor later put 3.5% of the junk back.
- **ClueBot NG is more precise.** Its flags were right 96.7% of the time against our 93.5%, on the
  5.2% of junk it undoes. Troll Radar covers more but makes more errors.
- **Home advantage.** The model was trained only on recent English Wikipedia edits. Wikimedia's model
  serves [47 languages][model-card], and this result says nothing about the others.
- **More history barely helped.** Training on 10 months instead of 1 added about 0.009 on September
  (0.6187 vs 0.6102).
- **Other people are already fast.** Half of the flagged junk was gone within 3.5 minutes. The queue
  matters most for the 25.7% that stayed up more than an hour.
- **The live labels miss some junk.** Recall is 97.1%, so a few undone edits will be graded as kept.
- **The drills leave out the network.** They ran on one machine with calls to page views, Wikipedia
  and Wikipedia's AI turned off. They also compare which edits got predictions, not the exact risks,
  because the order across topics differs between runs.
- **Past results are not live results.** The backtest replays history. Live performance may differ
  and will be reported separately.

## Quickstart

You need [uv](https://docs.astral.sh/uv/), Python 3.12, Docker, and Java 17 for the PySpark tests and
the training build.

### Tests and linters

```bash
uv sync --frozen
uv run pytest
uv run ruff check .
```

Integration tests also need Redpanda, Redis and PostgreSQL running:

```bash
docker compose up -d --wait
TROLLRADAR_INTEGRATION=1 uv run pytest
```

### Train the model

The trained model and the edit history are not in the repository, and the scorer needs
`data/model.json`. These commands download 15 months of public history, build the training rows,
fetch the scores from Wikipedia's AI, then train and run the October test:

```bash
uv run python -m trollradar.training.download
uv run python -m trollradar.training.build
uv run python -m trollradar.training.rival
uv run python -m trollradar.training.backtest
```

Wikimedia asks API users to identify themselves, so set `TROLLRADAR_CONTACT` in `.env` (see
[.env.example](.env.example)) and run with `uv run --env-file .env ...`, or export it in your shell.

### Run the live pipeline

Start the services, then run each stage in its own terminal:

```bash
docker compose --profile monitoring up -d --wait

uv run python -m trollradar.live.ingestor
uv run python -m trollradar.live.scorer
uv run python -m trollradar.live.checker
uv run python -m trollradar.web.app
```

The web app is at <http://localhost:8000> and Grafana is at <http://localhost:3000>. The defaults
work without a `.env` file; [.env.example](.env.example) lists the settings.

### Run the reliability drills

The drills need the Docker services, `data/model.json` and the October history file. They use
throwaway topics, a throwaway schema and a spare Redis database, so live data is not touched. Add
`--no-record` to leave `facts/m3-drills.json` as it is.

```bash
uv run python -m trollradar.live.drills
```

### Deploy for $0 a month

[docs/deploy-oracle-free.md](docs/deploy-oracle-free.md) puts the whole stack on one Oracle Cloud
Always Free ARM VM, with HTTPS and a budget alert.

### Regenerate FACTS.md

```bash
uv run python -m trollradar.facts
```

Each measuring command writes a JSON file in `facts/`, and this one renders them all. A test fails if
`FACTS.md` or the headline numbers above no longer match those files.

## Repository layout

```text
src/trollradar/
  memory.py, features.py   page and editor memory, model inputs (shared by training and live)
  facts.py, metrics.py     recording measured numbers, PR-AUC and calibration
  training/                download, Spark build, tuning, backtest, Wikipedia's AI scores
  live/                    ingestor, scorer, checker, replay, drills, live report
  web/                     FastAPI app, queries and the static page
sql/schema.sql             tables and the triggers that protect predictions
monitoring/                Prometheus config and the Grafana dashboard
deploy/                    Caddyfile and the VM setup, deploy and teardown scripts
docs/                      definitions, backtest notes, architecture, deployment guide
facts/                     measured numbers as JSON, the source of FACTS.md
tests/                     unit, Spark, integration and documentation tests
.github/workflows/ci.yml   lint, tests, and integration tests on Redis and PostgreSQL
docker-compose.yml         local services
docker-compose.prod.yml    the full production stack
```

## Privacy, safety and data attribution

- Troll Radar reads public data and never edits Wikipedia.
- It stores no usernames, edit summaries or edit text. An editor becomes a one-way hash and a summary
  becomes a length. The hash has no secret key, so treat it as a pseudonym: someone with a list of
  user IDs could recompute it. It is never sent to the web page.
- Redpanda deletes events after 24 hours. Predictions and outcomes stay in PostgreSQL.
- The public page shows article titles and undo risk. It does not show who made or undid an edit, and
  it says that a high score is not a judgement of the editor.

Data sources:

- Live edits: [Wikimedia EventStreams](https://stream.wikimedia.org/?doc)
- Daily readers: [Wikimedia Pageviews API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/)
- Wikipedia's AI scores: [Lift Wing](https://wikitech.wikimedia.org/wiki/Machine_Learning/LiftWing),
  `revertrisk-multilingual`
- Training history: [`mediawiki_history` dumps](https://dumps.wikimedia.org/other/mediawiki_history/readme.html)
- Article text on English Wikipedia is available under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This repository contains none of it.

The Wikimedia Foundation is not involved in this project and does not endorse it. The code is under
the [MIT License](LICENSE).

[model-card]: https://meta.wikimedia.org/wiki/Machine_learning_models/Production/Multilingual_revert_risk
