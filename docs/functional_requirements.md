# Functional Requirements

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---|---|
| FR-01 | User can upload a single image through the web application. | Must | Successful upload of a valid supported image. |
| FR-02 | System validates file extension, MIME/content, size, and decodability. | Must | Invalid type, oversized, and corrupt files are rejected. |
| FR-03 | System handles RGB conversion and model preprocessing consistently. | Must | Same preprocessing function is reused and tested for training/evaluation/inference. |
| FR-04 | System classifies the supported fruit type. | Must | Returns a supported class or explicit unknown/unsupported outcome. |
| FR-05 | System classifies visible quality as GOOD, MIXED, or BAD when the required labels are approved and represented in training data. | Must, data-gated | Label definitions and class-level test evidence exist. |
| FR-06 | System returns confidence information for the prediction. | Must | Confidence value is included in response and documented as a model score, not a guarantee. |
| FR-07 | System marks low-confidence or unsupported predictions for human review. | Must | Threshold/abstention tests show `review_required=true` when conditions are met. |
| FR-08 | User can view the uploaded image and prediction result. | Must | End-to-end web workflow is usable. |
| FR-09 | User can confirm or correct a prediction. | Should | Correction is recorded with audit context in a later increment. |
| FR-10 | System stores prediction history. | Later | Database-backed history and access rules are implemented. |
| FR-11 | Manager can view quality statistics. | Later | Dashboard aggregates approved, traceable predictions. |
| FR-12 | Admin can manage active model version. | Later | Versioned model registry/configuration is available. |

## Business rules

- BR-01: One image represents one target fruit for the MVP.
- BR-02: `MIXED` means a single fruit's borderline/intermediate visible condition according to the project annotation rubric. It does not mean multiple fruits with different quality states.
- BR-03: If the image contains multiple fruit instances, no supported fruit, or an unclear target, the system must not force a single-fruit grade.
- BR-04: Human review is the final decision for low-confidence cases.
- BR-05: Predictions are advisory and are not a food-safety certificate.
