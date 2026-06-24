# TakeMeter — Classifying Discourse Quality in r/mlb

A fine-tuned text classifier that sorts baseball-subreddit comments into three kinds of
discourse: **analysis**, **hot_take**, and **reaction**. Built for AI201 Project 3.

> **Status:** complete. Evaluation report filled with real results from the Colab run.

---

## 1. Community and why these labels matter

The classifier studies **r/mlb** (with **r/baseball** comments added to widen the pool), the
main Major League Baseball discussion communities. Baseball discourse is saturated with stats
(WAR, OPS+, ERA, FIP, wRC+), which makes the distinction between *reasoning from evidence* and
*just asserting a take* unusually crisp — a regular instantly recognizes the difference
between a stat-backed HOF argument and someone yelling that a player is overrated. That
community-internal distinction is what the labels capture.

## 2. Label taxonomy

| Label | One-sentence definition |
|---|---|
| `analysis` | A structured argument backed by specific, verifiable evidence (stats, history, mechanics); the reasoning stands without the opinion. |
| `hot_take` | A bold opinion asserted without real supporting evidence — may cite a stat decoratively but doesn't reason from it. |
| `reaction` | An immediate emotional response to a moment, with little or no argument. |

Two examples each, full decision rules, and the hardest edge case are in
[`planning.md`](./planning.md). Two per label, drawn from the real data:

- **analysis:** *"You have the Tigers 9th? They have the 4th best ERA, the largest run differential, and the best record."* · *"Schmidt played 300 fewer games but had 22 more WAR and a 15-point wRC+ advantage."*
- **hot_take:** *"Skubal. Anyone else is wrong."* · *"Griffey is, by just about any meaningful metric, a worse player than Trout."*
- **reaction:** *"He dropped the ball!!! He dropped the ball!!"* · *"COMING IN HOT...DUCK!!"*

## 3. Dataset

- **Source:** 207 public comments scraped from **r/mlb** and **r/baseball**.
- **How collected:** pulled via the **pullpush.io** public Reddit-archive API from Google
  Colab. Reddit's own `.json` endpoints now block unauthenticated requests from cloud IPs
  (our first Colab scrape returned zero rows), so pullpush (no auth required) was used. Two
  passes pulled ~1,150 raw comments; after cleaning (dedupe, strip links/quotes, keep
  20–500 chars) and labeling, 207 take-bearing comments remained.
- **Labeling process:** AI-assisted with human review. Claude pre-labeled every comment
  against the decision rules in `planning.md`; the 15 hardest cases were flagged in a `notes`
  column and reviewed/corrected by hand. Comments that aren't "takes" — logistics (giveaways,
  blackouts, weather), jokes, trash talk, one-line replies — were dropped, not forced into an
  "other" bucket. **Notably, only ~30% of raw comments were take-bearing**; the rest were
  social/logistical chatter. (Disclosed in the AI Usage section.)
- **Label distribution:**

  | Label | Count | Share |
  |---|---|---|
  | analysis | 86 | 41.5% |
  | hot_take | 54 | 26.1% |
  | reaction | 67 | 32.4% |
  | **Total** | **207** | |

  No class exceeds 70%; each exceeds 20%.
- **Splits:** 70/15/15 train/validation/test, stratified by label (handled in the notebook).

### Three genuinely hard-to-label examples and how I decided

1. **"His batting average is 250. He's a terrible fielder. The most overpaid player ever."**
   → **hot_take.** It cites a stat (.250), so it looks like analysis, but the number is used
   dismissively as decoration, not as part of a real argument. *Rule: strip the opinion — if
   no genuine supporting evidence remains, it's a hot take.*
2. **"Collapsing against the Yankees in the ALCS isn't being exposed? Everyone was singing
   his praises, then he goes against Judge, Stanton and the lineup and shits the bed."**
   → **analysis.** The tone is hot and contrarian (looks like a hot take), but the backbone
   is a specific, verifiable event (the ALCS performance) used as evidence. *Rule: tone
   doesn't decide the label; argumentative substance does.*
3. **"Seven innings of one-hit ball with 11 Ks.. I love games like this."** → **reaction.**
   "I love games like this" reads like a standing opinion, but it's bound to a specific game
   just watched. *Rule: moment-bound expression is a reaction even when it voices a
   preference.*

## 4. Model and fine-tuning

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Platform:** Google Colab, free **T4 GPU**.
- **Approach:** added a 3-class sequence-classification head and fine-tuned end-to-end with
  the HuggingFace `Trainer`, keeping the best checkpoint by validation accuracy.
- **Key hyperparameter decision:** **3 epochs at learning rate 2e-5.** With only ~145
  training examples, more epochs risk memorizing the training set rather than learning the
  analysis/hot_take/reaction distinction; 3 epochs at the standard BERT fine-tuning LR adapts
  the head without overfitting. (Batch size 16 fits the T4 comfortably.)

## 5. Baseline

A zero-shot baseline using Groq **`llama-3.3-70b-versatile`**: each test comment is classified
with no task-specific training, via a prompt that names the task and community, defines each
label, gives one example per label, restates the decision rules, and forces a single-label
output. The notebook runs it over the **same locked test set** as the fine-tuned model and
parses each response to a label. **Labels were authored independently of this model**, so the
baseline is a genuine comparison and not grading its own work.

## 6. Evaluation report

Test set: 32 comments (analysis 13, hot_take 9, reaction 10), identical for both models.

### Headline numbers

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Zero-shot baseline (Groq llama-3.3-70b) | **0.750** | — |
| Fine-tuned DistilBERT | **0.563** | **0.429** |
| **Difference** | **−0.188** (regression) | |

The fine-tuned model **lost to the baseline by 18.8 points**. That is the headline result,
and the confusion matrix below explains exactly why.

### Per-class metrics (fine-tuned DistilBERT)

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.545 | 0.923 | 0.686 | 13 |
| hot_take | 0.000 | 0.000 | **0.000** | 9 |
| reaction | 0.600 | 0.600 | 0.600 | 10 |
| **macro avg** | | | **0.429** | 32 |

*(Baseline per-class report is in the Section 5 output; the required per-class metrics for the
fine-tuned model are above.)*

### Confusion matrix (fine-tuned), rows = true, cols = predicted

| true \ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 12 | 0 | 1 |
| **hot_take** | 6 | 0 | 3 |
| **reaction** | 4 | 0 | 6 |

**The entire `hot_take` column is zero — the model never predicted `hot_take` even once.**
All 9 true hot takes were pushed into `analysis` (6) or `reaction` (3). `analysis` became the
default catch-all (recall 0.92 but precision only 0.55 — it over-predicts), and the model
collapsed onto the classes it could most easily pattern-match. This is **minority-class
collapse on the hardest boundary**, not random error. (`confusion_matrix.png` is the
supplementary image.)

### Three wrong predictions and why

All three are real `hot_take` test comments the model misclassified — each misread through a
*different* lexical cue, which is the heart of the failure.

1. **"I'm a big time Tigers fan... Brooks Robinson was the greatest 3rd baseman ever. Clemente
   and Mays are in there too, maybe even Kaline."** — true `hot_take`, predicted **analysis**.
   It's packed with player names and a comparative "greatest ever" frame, which lexically
   resembles the HOF *arguments* in the analysis class — but it supplies no evidence, just
   assertion. The model read the vocabulary, not the (absent) reasoning.
2. **"There's nothing boring about a 7 inning, 1 hit, 11 Ks outing."** — true `hot_take`,
   predicted **analysis**. The textbook one-stat hot take: it contains numbers (7 IP, 1 hit,
   11 K), so the model saw "stats → analysis," even though the stats are decorative and the
   comment is just asserting an aesthetic opinion.
3. **"Really - he's just in another level. Skooooobs."** — true `hot_take`, predicted
   **reaction**. Short, exclamatory, and emotive ("Skooooobs"), so it pattern-matched the
   short-burst style of the reaction class — but it states a standing opinion ("another
   level"), not a moment-bound feeling.

Together these show *both* directions of the hot_take collapse: stat/name vocabulary pulls it
toward `analysis`, emotive brevity pulls it toward `reaction`, and nothing was left to anchor
`hot_take`.

### Reflection: what the model captured vs. what I intended

I intended the model to learn **argumentative structure** — whether a comment reasons from
evidence. What it actually learned is a set of **lexical proxies**: numbers and player names →
`analysis`; short, emotive, all-caps → `reaction`. `hot_take` has no surface signature of its
own — a hot take *looks* like analysis (names, stats) or like a reaction (emotion, brevity),
and its defining feature is an *absence* (assertion without evidence), which DistilBERT can't
represent from ~37 training examples. So the specific, concrete failure pattern is: **the
model dropped the `hot_take` class entirely and split it across its two lexical neighbors**,
6 toward analysis and 3 toward reaction. The class that required reading *structure* rather
than *surface* is exactly the one that collapsed — a direct, measurable instance of the gap
between the label definition and the model's decision boundary.

Against the "good enough" bar in planning.md (beat baseline, macro-F1 ≥ 0.70, no class F1 <
0.55), the model **fails on all three** — which is an honest and informative outcome for a
145-example fine-tune on a subjective boundary, not a bug.

### Sample classifications

Five test comments run through the fine-tuned model. Confidence = softmax probability of the
predicted class.

| Comment | True | Predicted | Confidence | Note |
|---|---|---|---|---|
| "You have the Tigers 9th? They have the 4th best ERA, the largest run differential..." | analysis | analysis | 0.38 | Correct — dense, specific, verifiable stats; the clearest analysis signature, and the model's *highest*-confidence call here. |
| "He dropped the ball!!! He dropped the ball!!" | reaction | reaction | 0.36 | Correct — short, repeated, moment-bound; textbook reaction. |
| "There's nothing boring about a 7 inning, 1 hit, 11 Ks outing" | hot_take | analysis | 0.37 | Wrong — decorative stats read as evidence. |
| "Really - he's just in another level. Skooooobs" | hot_take | reaction | 0.35 | Wrong — emotive brevity read as reaction. |
| "Bo Nix can probably pitch better than some of these guys." | hot_take | reaction | 0.36 | Wrong — hot_take collapse; lands in reaction. |

**Confidence observation:** every prediction sits between **0.35 and 0.38**, barely above the
**0.33 chance level** for three classes — including the *correct* ones. The model isn't
confidently wrong so much as uniformly uncertain: it never built sharp decision boundaries
from ~145 training examples, so even its right answers are near-guesses. A useful informal
calibration read — high confidence would not have meant much here, because there is almost no
confidence spread to begin with.

## 7. AI Usage

At least two specific instances (plus annotation disclosure):
1. **Annotation assistance (disclosed):** I directed Claude to pre-label all scraped comments
   using the `planning.md` decision rules and to flag borderline cases. It produced the
   labeled CSV with a `notes` column on the 15 hardest; I reviewed every flagged case and the
   class boundaries, correcting where I disagreed before locking the file.
2. **Data-pipeline help:** I directed Claude to write the Colab scraper. Its first version
   used Reddit's `.json` API, which returned zero rows from Colab (cloud-IP block); I had it
   switch to pullpush.io, which worked. I also had it add r/baseball to fix a shortage of
   `reaction` examples.
3. **Failure-pattern analysis (Milestone 6):** I took the confusion matrix and the
   misclassified test comments to an LLM and asked for the common theme. It identified that the
   entire `hot_take` column was zero — a full class collapse — rather than scattered errors,
   and that the misclassified hot takes split by surface style (stat/name-heavy → analysis,
   short/emotive → reaction). I verified this by re-reading all 9 misclassified hot takes
   against the matrix counts (6 to analysis, 3 to reaction), which matched, and used it as the
   backbone of the error analysis above.

## 8. Spec reflection

- **One way the spec helped:** the spec's insistence on a precise, mutually-exclusive
  taxonomy with explicit decision rules forced the one-stat-hot-take rule up front, which is
  exactly the boundary that turned out to matter most in both annotation and model errors.
- **One way the implementation diverged:** the spec assumes ~200 cleanly labelable posts are
  readily collected, but only ~30% of real r/mlb comments are take-bearing, so I scraped a
  much larger raw pool (~1,150) across two subreddits and two passes, and documented the
  filtering — a divergence driven by the reality of the data rather than the plan.

## 9. Files

| File | What it is |
|---|---|
| `planning.md` | Community, labels, edge cases, data plan, metrics, threshold, AI plan |
| `takemeter_mlb_dataset.csv` | 207 real labeled examples (`text`, `label`, `notes`) |
| `takemeter_notebook.ipynb` | Filled training + baseline notebook |
| `evaluation_results.json` | Metrics from the run *(download from Colab)* |
| `confusion_matrix.png` | Confusion matrix image *(download from Colab)* |

## 10. How to reproduce

1. Open the notebook in Colab; set runtime to **T4 GPU**.
2. Add `GROQ_API_KEY` in Colab Secrets (key icon) and enable notebook access.
3. Run top to bottom; upload `takemeter_mlb_dataset.csv` when prompted.
4. Download `evaluation_results.json` and `confusion_matrix.png` and commit them (already
   reflected in the evaluation report above).
