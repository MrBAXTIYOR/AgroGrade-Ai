# Acceptance Criteria

## A. Phase 1 exit criteria

Phase 1 is complete when all requirements below are documented and reviewed. These criteria validate the requirements phase; they do not claim that an ML model already meets performance targets.

| ID | Phase 1 acceptance criterion | Status |
|---|---|---|
| AC-P1-01 | Business problem and intended value are written clearly. | Complete |
| AC-P1-02 | Primary and secondary users are identified. | Complete |
| AC-P1-03 | MVP includes one target fruit per image. | Complete |
| AC-P1-04 | Good / Mixed / Bad are recorded as requested product categories. | Complete with label-definition gate |
| AC-P1-05 | `MIXED` has a proposed single-fruit definition and is explicitly distinguished from FruitNet's source meaning. | Complete; domain-expert approval required before labelling |
| AC-P1-06 | Target customer and web platform are recorded. | Complete |
| AC-P1-07 | Low-confidence predictions are routed to human review. | Complete |
| AC-P1-08 | In-scope and out-of-scope capabilities are documented. | Complete |
| AC-P1-09 | Input and output contracts are documented. | Complete |
| AC-P1-10 | Dataset conflicts and risks are documented with mitigation gates. | Complete |
| AC-P1-11 | Model performance goals are distinguished from achieved results. | Complete |
| AC-P1-12 | Requirements documents are versioned and available in the project repository. | Pending repository commit |

**Phase 1 decision:** Approved with a mandatory dataset compatibility gate. Phase 2 may start with dataset research and audit. Model training is blocked until the `MIXED` label definition and source-image compatibility are proven.

## B. Phase 2 data gates before training

- [ ] Download the exact dataset version and record source URL, DOI/version, retrieval date, license, archive size, and SHA-256.
- [ ] Reconcile repository metadata, paper counts, and actual downloaded file counts.
- [ ] Inspect samples from every fruit-type × quality combination.
- [ ] Confirm one target fruit per image for every image used in the single-fruit training set.
- [ ] Explicitly exclude multi-fruit `Mixed` images from the single-fruit classification dataset unless they are relabelled under a defensible single-fruit rubric.
- [ ] Approve a written `GOOD` / `MIXED` / `BAD` annotation guide with a domain specialist.
- [ ] Confirm every supported class has sufficient valid samples for train/validation/test.
- [ ] Create a local/target-domain external test set before final model claims.
- [ ] Split source groups before augmentation and verify there is no duplicate or near-duplicate leakage.

## C. Provisional model targets — not achieved results

The previous planning targets are retained as provisional goals only:

- Macro F1 ≥ 0.85.
- BAD-class recall ≥ 0.90 (higher recall is desirable because missed defects are costly).
- Per-class recall ≥ 0.75.

These targets must be reviewed after dataset audit and a baseline experiment. If the targets are changed, record the reason before test evaluation. The final test set must remain untouched during model selection and threshold tuning.
