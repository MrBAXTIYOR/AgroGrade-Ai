# Product & Model Requirements

## 1. Product decisions

| ID | Area | Approved requirement |
|---|---|---|
| PR-01 | Image scope | One target fruit per input image. |
| PR-02 | Quality taxonomy | `GOOD`, `MIXED`, `BAD`, with project-level single-fruit definitions. |
| PR-03 | Customer | Fruit warehouse and quality-control companies. |
| PR-04 | Platform | Web application. |
| PR-05 | Uncertainty policy | Low-confidence predictions require human review. |
| PR-06 | Use | Decision support; human inspector retains final authority. |

## 2. Model task

The MVP is an image-classification system. The model must produce:

- `fruit_type`: one of the fruit classes included in the approved dataset/model, or `unknown/unsupported` when the input is outside scope.
- `quality`: `GOOD`, `MIXED`, or `BAD`, or an abstention/review state when the input is uncertain or unsupported.

The initial implementation may use a single combined class head (fruit-type × quality) as a baseline. A multi-task architecture with separate fruit-type and quality heads is an experiment, not a Phase 1 requirement. Architecture selection is deferred until the data audit and baseline experiments.

## 3. Initial input contract

| Field | Requirement |
|---|---|
| File types | JPEG, JPG, PNG, WebP (subject to decoder support) |
| Maximum upload size | 10 MB initial application limit; configurable |
| Image channels | Convert to RGB consistently |
| Image contents | One target fruit; unsupported/multiple-fruit images are rejected or routed to review |
| Model tensor size | 224 × 224 is an initial experiment setting, not a fixed product constraint |
| Corrupt image | Reject with a clear validation error |

## 4. Initial output contract

Example only; confidence and threshold behaviour must be validated before production use:

```json
{
  "success": true,
  "prediction": {
    "fruit_type": "apple",
    "quality": "GOOD",
    "confidence": 0.94
  },
  "review_required": false,
  "model_version": "v1"
}
```

For uncertain results, `review_required` must be `true`. If the system cannot safely produce a supported class, it must return an abstention/review result rather than force the highest-scoring class.

## 5. Fruit-type scope

FruitNet is a candidate source containing apple, banana, guava, lime, orange, and pomegranate. These six types are not automatically the final business scope. The final supported fruit list must be approved after checking the target warehouse's product mix and the dataset audit. A fruit type not included in the approved model must be reported as unsupported/unknown.

## 6. Non-goals and safety boundary

The application assesses visible external appearance only. It must not claim to detect internal defects that are not visible, certify food safety, or guarantee export eligibility. Human inspection remains mandatory for uncertain or high-consequence decisions.
