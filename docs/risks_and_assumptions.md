# Risks, Conflicts & Assumptions

## 1. Confirmed conflict: single-fruit scope vs FruitNet Mixed

**Product decision:** one target fruit per image.  
**Selected taxonomy:** Good / Mixed / Bad.

FruitNet contains Good, Bad, and Mixed folders. The original dataset paper describes six fruits and three quality folders but does not provide a sufficiently precise per-image operational definition for the `Mixed` label in its abstract/specification. A later 2025 study explicitly describes FruitNet `Mixed` images as images containing both fresh and rotten items and omits those images from a single-image freshness-classification dataset.

**Impact:** FruitNet's source `Mixed` label must not be directly mapped to AgroGrade AI's single-fruit `MIXED` label.

**Mitigation:** define the project's `MIXED` category as a single-fruit borderline/intermediate visible condition; get a domain expert to approve the annotation rubric; manually audit samples; collect/relabel suitable single-fruit images. If this cannot be done, do not train a three-class single-fruit classifier yet. Use a human-review/abstention outcome for borderline samples until suitable data exists.

## 2. Dataset imbalance

The Project-AgML Hugging Face conversion lists 19,526 images: Bad 6,788, Good 11,664, Mixed 1,074. Mixed is only about 5.5% of the total. The published FruitNet per-fruit counts also show a strong concentration of Good-quality pomegranate examples (5,940) compared with the other Good fruit categories (roughly 1.1k each).

**Impact:** A model may favour the majority classes or learn a fruit-specific bias. Aggregate accuracy may hide poor recall for minority classes.

**Mitigation:** report per-class and fruit-type × quality metrics; inspect label distribution; consider class-weighted loss or balanced sampling only after the split; obtain additional single-fruit Mixed examples; do not create test samples by augmentation.

## 3. Metadata/count inconsistency

The Mendeley V3 description says 14,700+ images, while the original paper's detailed table and the AgML Hugging Face conversion report 19,526. The repository version and actual downloaded archive must be treated as the source of truth for the local dataset manifest.

**Mitigation:** record the exact Mendeley version/DOI, retrieval date, archive checksum, extracted file count, and per-folder counts. Do not hard-code expected counts before verifying the downloaded archive.

## 4. Fruit type coverage and local-domain gap

FruitNet documents apple, banana, guava, lime, orange, and pomegranate. The actual warehouse may handle different or additional fruits, including locally important varieties not represented in this source.

**Impact:** the model may reject or misclassify unsupported fruits and may not generalize to Uzbekistan warehouse conditions.

**Mitigation:** confirm the target business fruit list; mark unsupported fruit as unknown; collect a target-domain dataset from local warehouses and camera conditions; reserve an external local test set.

## 5. Image capture and image composition

FruitNet reports images captured on three mobile phone models, with different angles, backgrounds, and lighting conditions. This diversity is useful but does not prove that the images match warehouse cameras, conveyor conditions, packaging, distance, or clutter.

**Mitigation:** define a capture protocol, audit whether one fruit is clearly the target, and evaluate on real target-site images before any operational claim.

## 6. Ambiguous quality standard

Good/Mixed/Bad are not self-defining technical labels. Different inspectors may disagree about borderline fruit, bruising, surface scars, discoloration, mould, or decay.

**Mitigation:** create an annotation handbook with visual examples and exclusion rules; use two independent annotators for a sample; adjudicate disagreements with a domain expert; measure inter-annotator agreement.

## 7. Confidence is not probability of correctness by default

A softmax score may be overconfident and can be unreliable on images outside the training distribution.

**Mitigation:** calibrate on validation data; set a review threshold based on the cost of errors; include an out-of-scope/unknown policy; do not interpret confidence as a safety guarantee.

## 8. High-consequence misclassification

A Bad fruit predicted as Good may pass into a downstream process. A model prediction should not be the sole basis for food-safety or export-compliance decisions.

**Mitigation:** human review for low-confidence and high-risk contexts; explicit disclaimer; define quality-control SOPs with the customer; track false-Good errors separately.

## 9. Dataset licensing and attribution

Mendeley lists FruitNet under CC BY 4.0. Keep author, title, DOI/version, source URL, and license attribution with dataset documentation and redistributed artifacts. Verify the exact version and license at download time.

## 10. Assumptions to validate

- The first release is a web app used by an inspector, not an automated conveyor controller.
- One uploaded image contains one primary target fruit.
- The approved fruit list is determined by the dataset audit and target customer needs.
- A domain expert can approve the single-fruit Good/Mixed/Bad label rubric.
- Human review is available for uncertain results.
