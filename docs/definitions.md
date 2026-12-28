# Definitions and pass marks

Written on 2026-12-28, before any October 2026 result was computed.

## What we predict

- **New user:** logged out (including temporary accounts), or a registered account with 100 or
  fewer earlier edits. Bots are excluded.
- **Edit we score:** an edit by a new user to an existing English Wikipedia article. The edit
  that creates a page is excluded. So are edits where an administrator later hid the author,
  summary or text, because the history no longer shows what they looked like.
- **Junk:** the edit was undone by someone else within 48 hours. "Undone" means a later version
  of the page is identical to one from before the edit. People undoing their own edits do not
  count. Some undone edits are honest mistakes, so this is not a measure of lies or bad intent.
- **Known at the time:** a prediction may use only what had happened before the edit was saved.
  An earlier edit counts as undone only after the moment it was undone.

## Data split

| Part | Dates | Used for |
|---|---|---|
| Warm-up | 2025-08-01 to 2025-10-31 | filling the page and user history only |
| Train | 2025-11-01 to 2026-08-29 | fitting the model |
| Validate | 2026-09-01 to 2026-09-28 | every choice: features, settings, thresholds |
| Test | 2026-10-01 to 2026-10-28 | one run, after all choices are frozen |

Each part stops at least two days before the next one starts, so its 48-hour answers were known by
then. November 2026 is not used
because the idea was explored on it.

## Rivals

- **Wikipedia's AI:** Wikimedia's multilingual revert-risk model, through its public API, on a
  random sample of test edits from all pages.
- **ClueBot NG:** Wikipedia's anti-vandalism bot, from its own edits in the history. It flags few
  edits, so we compare at the same number of flags. A flag is right if the edit was junk and the
  undo stood. An undo did not stand if an account that is not a new user reversed it within 48
  hours. The same rule grades both sides. It leans towards the bot, because everything the bot
  undoes starts out counted as junk.

## Pass marks for M1

1. **Go/no-go:** on the random sample from all pages, our PR-AUC is above Wikipedia's AI, with
   the 95% interval of the difference (resampling pages) above zero.
2. We are ahead in each of the four test weeks.
3. The no-look-ahead tests fail when a leak is planted and pass otherwise.

If 1 fails, the project stops and the owner decides what to do next.

PR-AUC runs from 0 to 1 and scores how well the riskiest edits are ranked first. Guessing at
random scores the share of junk, about 0.2.
