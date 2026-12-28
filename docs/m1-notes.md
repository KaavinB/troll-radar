# M1: does it beat Wikipedia's AI?

Yes, on the rule set in [definitions.md](definitions.md) before the test. Every number here comes
from [FACTS.md](../FACTS.md).

## Result

Both systems ranked the same 11,934 random new-user edits from October 2026. A perfect ranking
scores 1. A random one scores about 0.2.

| | Us | Wikipedia's AI |
|---|---|---|
| Ranking score (PR-AUC) | 0.619 | 0.519 |
| Flags that were right when catching half the junk | 61.5% | 46.5% |
| False alarms when catching half the junk | 752 | 1,378 |

Our lead is 0.099, with a 95% interval of 0.078 to 0.121. We were ahead in all four weeks.

## Why it wins

Wikipedia's AI reads the text of one edit. We never read the text. We remember what happened
before: how often this page's new-user edits get undone, and how often this person's were.

On September, taking away the page memory cost 0.047 and taking away the user memory cost 0.028.

## Where it loses

- **Editors we have not seen before.** Wikipedia's AI is better on these (0.657 against 0.620).
  With no history to remember, reading the text wins.
- **ClueBot NG on its own ground.** The bot undid 5.2% of the junk and 96.7% of its flags were
  right. At the same number of flags, 93.5% of ours were. The bot is more careful; we cover more.

## Limits

- "Junk" means undone by someone else within 48 hours. Some of those edits were honest mistakes,
  and an experienced editor later put 3.5% of them back.
- 65 of the 12,000 sampled edits were no longer public and one never got an answer, so neither
  side was graded on them.
- This is a test on past data. Live results come in M4 and are reported separately.

## How it works

1. `training/download.py` reads 15 months of Wikipedia's public edit history. It keeps no
   usernames or edit text.
2. `training/build.py` is a Spark job that replays the history in time order, page by page and
   user by user. It writes down what we would have known just before each new-user edit.
3. `training/tune.py` compares options on September 2026 only.
4. `training/backtest.py` trains the chosen model and runs the October test.
5. `training/doubts.py` checks afterwards whether the lead depends on how the test was set up.

The page and user memory in `memory.py` is plain Python. The live scorer will use the same code,
so the live numbers are computed the same way as the training numbers.
