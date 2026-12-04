# Ground-truth review: analysis plan

Version 1, 2026-12-04. Written before any reviewer answer existed (0 of 98 answered by either reviewer).
Everything marked **Proposed** is a draft by Shadab's Claude and still needs a decision by Shadab and
Alexandros. Close the open decisions (section 9) before the first answer is given, then freeze this file
(commit it, or upload it to OSF) and change it only through section 10.

This file says nothing about the pipeline's labels, so the reviewers may read it. How the clips were
selected, and the pipeline's labels, are in `set_flow.md`, which is kept out of the repository until both
reviewers have finished.

## 1. Aim

Measure how well the crowd-cycling pipeline's two judgements agree with human judgement on the 98
ground-truth clips:

- Q1: does the Follower take the Leader's traffic behaviour into account when crossing?
- Q2: do the two cyclists know each other?
- The 2x2 cell that follows from Q1 and Q2.

The main number for the paper is how often a pair the pipeline calls "cyclist following" is cyclist
following by human judgement.

## 2. Review protocol (as the reviewers see it)

Review form: crowd-cycling commit `2d0dae5`, https://crowd-cycling.mobility-squad.com, one private link
per reviewer. For each of the 98 clips (about 11 s, in a fixed shuffled order; the Leader is boxed in red
and the Follower in blue), a reviewer:

1. Watches the video (replay and 0.5x speed allowed).
2. Answers Q1 yes or no. Optionally, comments on the answer.
3. Answers Q2 yes or no. Optionally, comments on the answer.
4. Goes to the next video.

The questions and the guidance under each, verbatim from the form (questions and guidance by
Alexandros, 2026-11-30 and 2026-12-01):

- **Q1. Does the Follower appear to take the Leader's traffic behaviour into consideration?**
  This is about the decision to cross: does the Follower appear to base when and where they cross on
  what the Leader does (for example: crosses when the Leader crosses, through the same gap in traffic,
  or waits while the Leader waits)? Riding close behind in the same direction is not enough on its own.
- **Q2. Do the cyclists appear to know each other?**
  Answer yes only if something concrete suggests they know each other (for example: they talk, ride
  side by side, arrive and leave together, an adult with a child). Riding close together in the same
  direction is not enough on its own; if nothing concrete points to it, answer no.

The form never mentions the matrix, its cells or "cyclist following". Answers can be changed until the
reviewer is done; the server keeps every save in an append-only log with a timestamp.

## 3. Reviewers

- Reviewer 1: Pavlo Bazilinskyy. Reviewer 2: Alexandros Rouchitsas.
- They review independently and do not discuss clips until both are done. Neither sees the pipeline's
  labels, the VLM answers, `set_flow.md` or the other reviewer's answers (the form only returns a
  reviewer's own answers; the export is only on the TU/e network).
- Limitation to report: both are co-authors who know the research question and the 2x2, so they are
  blind to the pipeline's labels but not naive about the study. Pavlo has administered the form's
  machines; he should not open the answer files or the key while reviewing.

## 4. Agreement between the reviewers

For Q1 and Q2 separately, on the clips both reviewers answered:

- Percent agreement and Cohen's kappa, with 95% confidence intervals from 10,000 bootstrap resamples of
  clips (seed 20261204).
- The share of "yes" for each reviewer (prevalence and bias), since kappa is low when nearly all answers
  are the same.
- The same for the derived cell (4 categories).

**Proposed:** kappa of at least 0.60 on both Q1 and Q2 counts as adequate. If either is lower, the
question or its guidance is revised and tested on new clips. The set is not re-reviewed with the
revised guidance, since both reviewers would already have seen it.

With 98 clips, the 95% interval of kappa is expected to be roughly plus or minus 0.15 to 0.20.

## 5. The reference label of each clip

- A clip where both reviewers give the same answer to a question takes that answer.
- **Proposed:** for disagreements, the two reviewers meet after both have finished, without the
  pipeline's labels, rewatch the clip and agree an answer. Their first answers are kept and reported
  (section 4 uses only the first answers). A clip they cannot agree on is "unresolved" for that
  question.
- **Alternative to decide:** a third reviewer, who has not seen the study, settles the disagreements.

## 6. Clips left out of the pipeline evaluation

A clip is left out of the pipeline evaluation (section 7), and counted in the report, when:

- after section 5, the reviewers state in a comment that a box is not on a person riding a bicycle, or
  that the two do not cross one after the other (coded by the two reviewers together, before they see
  the pipeline's labels); or
- the question is unresolved (only for that question).

No other clips are left out after answers exist.

## 7. Agreement between the pipeline and the reviewers

The pipeline's answers are fixed in the files listed in section 11: Q1 A = yes, B = no; Q2 A = yes
(they know each other), B = no.

- **Q1:** on all clips with a pipeline Q1 answer (96; this includes the 11 old negatives). Report:
  - the 2x2 table of pipeline against reference;
  - accuracy and Cohen's kappa;
  - the share of the pipeline's "yes" that the reviewers also call yes, and the same for "no".
- **Q2:** the same, on all clips with a pipeline Q2 answer (85).
- **Cell:** on the 85 clips with both answers:
  - the 4x4 table and accuracy;
  - **primary:** the share of clips the pipeline calls "cyclist following" (Q1 yes, Q2 no) whose
    reference cell is also "cyclist following".
- **Riding:** the pipeline marked 2 clips as not riding (no Q1 or Q2). Report the reviewers' answers
  for them separately.

Proportions get Wilson 95% intervals; kappas get bootstrap intervals as in section 4.

## 8. What the results can and cannot be used for

- This set measures precision among pairs the pipeline keeps, not recall: every clip passed the
  pipeline's earlier steps (`set_flow.md`, section 5). No population rate of cyclist following is
  estimated from it.
- The set is mostly European (48 of 98 clips from Germany, Denmark and the Netherlands); results by
  region are exploratory.
- If the pipeline is changed because of these results (for example new thresholds in `gap_check.py`),
  this set becomes training data. The changed pipeline must then be evaluated on new clips, not on
  this set.
- Exploratory, and labelled as such: Gemma 4 31B and Qwen3.8-27B (answers frozen before the review)
  against the reference; patterns in the comments; results by region.

## 9. Open decisions (to close before the first answer)

1. The kappa threshold (section 4): 0.60, or another value?
2. Disagreements (section 5): discussion between the two reviewers, or a third reviewer?
3. ~~The 10 clips removed because the VLMs did not place them in a cell: keep them out or put them
   back?~~ **Decided 2026-12-04 (Shadab): keep them out.** The set stays at 98 clips. Report the step and
   its limits as in `set_flow.md`, section 3.
4. Freeze: commit this file and `set_flow.md` to the repository, or preregister on OSF (or both)?
5. Can the plan be shared with the reviewers before they start (it is written so it can be)?

## 10. Changes after freezing

Record any change made after the first answer here, with the date, the reason, and whether answers had
been seen.

| Date | Change | Reason | Answers seen? |
|---|---|---|---|
| | | | |

## 11. Frozen inputs (SHA-256, 2026-12-04)

These files hold the clips and the pipeline's and the VLMs' answers as they were before the review. They
are not in the repository (the key and the outputs hold the labels; the clips are YouTube footage), but
their hashes fix them.

| File | SHA-256 |
|---|---|
| Key with the pipeline's labels (`clips/ground_truth_key.csv`) | `30cc35c5e1aa5f90f405644010add824ea44175aeb08dc558a0944bab08d5526` |
| Review sheet (`clips/ground_truth/ground_truth.xlsx`) | `98e1cffff0efaeb094085f98e2ca479b20801e2df63dfa2bdf1d5505b79e5bfc` |
| The 98 videos, concatenated in name order | `f0ae9934da83834d947add005507ee60f1bdeeb1fcb3e68a1c1855c639894ee7` |
| `data/cyclist_camera_motion.csv` | `d0532508b49570300d33ef77af310fc79096180fad88498cf683266587b97d9d` |
| `data/cyclist_rider_motion.csv` | `3b8e8e2b2f5163924221667e107edc967a4cfb0b66f06e2f6ca2b858a58d5747` |
| `data/cyclist_companion_check.csv` | `b7529101a7ebad63a84c0e9be2a4017ab5478fd0b0a7687225d450eb011ad0f4` |
| `data/cyclist_vlm_2x2_review_gemma4-31b.csv` | `c40718e0e765cbdeb3f1e58d91b4daa942f03210ff87c4e89808d809a6aa4997` |
| `data/cyclist_vlm_2x2_review_qwen3.8-27b.csv` | `c639fc4ecddedb86bafa720a7c1280fc77c869f36d6bb61377d0e19062d4a288` |
