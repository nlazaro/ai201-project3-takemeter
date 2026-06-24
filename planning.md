# TakeMeter — planning.md

## Community: r/mlb (+ r/baseball)

The classifier studies discourse in **r/mlb**, the main Major League Baseball subreddit,
supplemented with **r/baseball** comments (the larger, more active sister sub) to widen the
pool. Baseball is an unusually good fit for this task: the community is saturated with stats
(WAR, OPS+, ERA, FIP, wRC+, OAA), which makes the line between *reasoning from evidence* and
*just asserting a take* sharp and checkable rather than purely subjective. A regular on the
sub instantly recognizes the difference between a stat-backed breakdown of a player's HOF
case and someone yelling that a player is overrated — that recognizable, community-internal
distinction is exactly what the labels encode. The sub also produces a natural spread of
discourse types: stat arguments, bold opinions, and live in-game reactions.

## Label taxonomy (3 labels)

### `analysis`
A structured argument backed by specific, verifiable evidence — stats, historical
comparison, or a mechanical/tactical observation. The reasoning would still stand if you
stripped out the opinion.
- *"You have the Tigers 9th? They have the 4th best ERA, the largest run differential, and the best record, and they're 10-2 against the AL East."*
- *"His ERA looks ugly but his FIP is a full run lower, which means defense and sequencing luck are hurting him, not the stuff."*

### `hot_take`
A bold, confident opinion asserted **without** real supporting evidence. It may mention a
stat decoratively, but it doesn't reason from it. The claim might even be true — the point
is that the post asserts rather than argues.
- *"Skubal. Anyone else is wrong."*
- *"Griffey is, by just about any meaningful metric you want to pick, a worse player than Trout."* (claims metrics, supplies none)

### `reaction`
An immediate emotional response to a specific moment, with little or no argument.
- *"He dropped the ball!!! He dropped the ball!!"*
- *"COMING IN HOT...DUCK!!"*

## Mutual exclusivity & decision rules

**One-stat hot take (analysis vs. hot_take).** A post cites a number but uses it as
decoration. *Rule:* strip the opinion framing — if specific, verifiable evidence remains
that genuinely supports the claim, it's `analysis`; if the stat is cherry-picked or merely
rhetorical, it's `hot_take`.

**Emotional outburst with an implied opinion (reaction vs. hot_take).** *Rule:* if the post
is bound to a specific moment and venting a feeling, it's `reaction`, even if a demand
("trade him") is embedded. A `hot_take` is a *standing position*, not a momentary explosion.

**Bold framing over real reasoning (hot_take vs. analysis).** *Rule:* tone doesn't decide
the label — argumentative substance does. A contrarian post with a verifiable backbone is
`analysis`.

## Hardest anticipated edge case

The **one-stat hot take** is the hardest case and the one most likely to fool the model:
surface features (a number, statty vocabulary) point toward `analysis`, but the *function*
of the stat is rhetorical. The model can see the number; it can't always tell whether the
number is load-bearing. This is the central gap between what the model learns (lexical cues)
and what the labels intend (argumentative structure), and it's analyzed in the README.

## Data collection plan

- **Source:** public comments from r/mlb and r/baseball.
- **Method:** scraped via the **pullpush.io** public archive API from Google Colab.
  Reddit's own `.json` endpoints now block unauthenticated requests from cloud IPs (the
  first scrape from Colab returned zero rows), so pullpush — a no-auth Reddit archive — was
  used instead. Two passes pulled ~1,150 raw comments.
- **Cleaning:** HTML-unescaped, whitespace-normalized, deduped; dropped deleted/removed,
  pure links/quotes, and anything outside 20–500 characters.
- **Annotation:** AI-assisted. Claude pre-labeled each comment against the rules above; every
  borderline case was reviewed and corrected by hand (see AI Tool Plan and the README AI
  Usage section). Comments that aren't "takes" at all — logistics (giveaways, blackouts,
  weather), jokes, trash talk, one-line replies — were dropped rather than forced into an
  "other" bucket.
- **Key finding from collection:** only ~30% of raw r/mlb/r/baseball comments are
  take-bearing; the majority are social/logistical chatter. This shaped the final size and
  is itself a documented result.

## Evaluation metrics and reasoning

Primary metric: **macro-F1** (unweighted mean of per-class F1), reported alongside overall
accuracy, per-class precision/recall/F1, and a confusion matrix. Macro-F1 is chosen over
raw accuracy because the interesting failure is the `analysis`↔`hot_take` boundary; accuracy
can look healthy while one class quietly collapses, whereas macro-F1 surfaces that
immediately. The confusion matrix is the diagnostic that tells us *which direction* the
errors run.

## "Good enough" performance (concrete threshold)

The fine-tuned model is "good enough" if it **(1)** beats the zero-shot Groq baseline on
overall accuracy, **(2)** reaches **macro-F1 >= 0.70**, and **(3)** has **no single class
with F1 below 0.55**. This mirrors the milestone's own framing (all per-class F1 >= 0.70 =
learning all distinctions) while allowing one weaker class on a genuinely hard, subjective,
~200-example task.

## AI Tool Plan

AI assistance (Claude) is used in three of the project's sanctioned ways:
1. **Label stress-testing:** generating boundary cases (one-stat hot takes, moment-bound
   demands, bold-but-backed claims) to pressure-test the taxonomy before annotating.
2. **Annotation assistance:** pre-labeling scraped comments against the rubric, with full
   human review and correction of borderline cases (disclosed in README AI Usage).
3. **Failure-pattern analysis:** in Milestone 6, feeding the misclassified test examples to
   an LLM to surface common themes (label pair, post length, sarcasm), then verifying each
   claimed pattern by re-reading the examples.

## Status

- [x] M1 community + labels + edge cases + decision rules
- [x] M2 data plan, metrics, threshold, AI tool plan (this doc)
- [x] M3 dataset: **207 real labeled examples** (`takemeter_mlb_dataset.csv`), with a `notes`
  column on the 15 hardest cases; distribution analysis 86 / hot_take 54 / reaction 67
- [x] Notebook wired (`LABEL_MAP`, Groq `SYSTEM_PROMPT`)
- [x] M4 baseline (Groq) accuracy 0.750 · M5 fine-tune accuracy 0.563 (regression, hot_take
  class collapsed — analyzed in README)
- [ ] M6 add sample-classification confidences · record demo
