# Registered Report or Article? (decision note, 2026-12-04)

Nature Human Behaviour offers Registered Reports, including secondary analyses of existing data. Its guidelines
(nature.com/nathumbehav/submission-guidelines/registeredreports, read 2026-12-04) set two conditions that
matter here:

- **Secondary registrations** are welcome "provided authors can supply sufficient evidence (e.g.
  self-certification; letter from independent gatekeeper) to confirm that they have had no prior access to the
  data in question".
- At Stage 2, authors of a secondary Registered Report must confirm "that no data (other than pilot data
  included at Stage 1) was subjected to the pre-registered analyses prior to AIP" (acceptance in principle).
  Stage 1 also expects a power analysis (0.95 or higher for every hypothesis test, or a Bayes factor plan) and
  pilot data for new methods.

## Why the Registered Report route does not fit

- The authors built CROWD and have worked with its footage and detector output since 2025; they cannot certify
  that they had no prior access to the data.
- The pipeline has already been run on 28,794 detector files (5,226 candidate pairs, Q1 for 331), and the full
  run over all 103,085 segments with a detector file started on 2026-12-04 (lin4080).
- A Registered Report would also need the whole study, including the ground-truth review, to wait for Stage 1
  review and acceptance in principle.

## Recommendation

Submit a regular **Article**, and keep its analysis credible the same way:

1. The ground-truth analysis plan (`docs/ground_truth/analysis_plan.md`) is already written before any answer;
   freeze it (commit and push, or OSF) before the first answer.
2. Write a second plan for the **main analysis** (prevalence of the four cells by country and city: exposure,
   confounders, model, hypotheses, multiple comparisons) and register it on OSF **before** anyone looks at
   prevalence results of the full run. Until then, the full run's outputs are used only for counts that do not
   bear on the hypotheses (how many pairs, how many with Q1 decided).
3. Report any analysis not in the plans as exploratory.

Decision: Shadab and Alexandros (open).
