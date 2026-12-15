# Decision Log

| ID | Decision | Status | Rationale / follow-up |
|---|---|---|---|
| ADR-001 | One target fruit per image | Approved | Keeps MVP a classification problem and avoids multi-object ambiguity. |
| ADR-002 | Quality labels: Good / Mixed / Bad | Approved at product level | `MIXED` needs a single-fruit operational definition and domain-expert sign-off. |
| ADR-003 | Target customer: fruit warehouse and QC companies | Approved | Primary workflow is inspector-assisted incoming/warehouse inspection. |
| ADR-004 | Initial platform: web application | Approved | Easy image upload, result display, and later history/dashboard. |
| ADR-005 | Low-confidence outputs require human review | Approved | Avoids forcing uncertain predictions into a grade. |
| ADR-006 | FruitNet is a candidate dataset, not an automatically approved training set | Approved | Source `Mixed` conflicts with single-fruit scope as described in later literature; class imbalance and metadata require audit. |
| ADR-007 | Human inspector retains final decision | Approved | The model is decision support, not food-safety or export certification. |

## Open gates

- **GATE-DATA-01:** Approve the single-fruit annotation handbook for Good/Mixed/Bad with a qualified domain expert.
- **GATE-DATA-02:** Determine whether FruitNet Good/Bad samples meet the one-fruit-per-image rule after visual audit.
- **GATE-DATA-03:** Source or create valid single-fruit Mixed examples; do not reuse FruitNet Mixed by assumption.
- **GATE-DATA-04:** Confirm target customer's supported fruit list and collect external local images.
- **GATE-DATA-05:** Verify exact downloaded archive version, license, checksum, and image counts.

## Phase status

**Phase 1: Approved with dataset compatibility gate.**  
Phase 2 dataset research and audit may begin. Model training cannot begin until the relevant data gates are passed.
