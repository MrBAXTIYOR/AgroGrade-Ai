# Problem Statement

## 1. Business context

Fruit warehouses and quality-control teams inspect incoming fruit to assess visible external condition and decide how products should be handled. Manual inspection can be time-consuming, difficult to scale consistently, and may vary between inspectors.

AgroGrade AI will provide an image-based decision-support tool that helps an inspector classify one fruit at a time. It will not replace the inspector or certify internal quality or food safety.

## 2. Problem statement

Fruit warehouse and quality-control companies need a faster and more consistent first-pass method for assessing the visible external condition of individual fruits. AgroGrade AI aims to support this workflow by using computer vision to identify the fruit type and classify its visible external condition as Good, Mixed, or Bad, while routing uncertain predictions to a human inspector.

## 3. Target users

### Primary user — Quality Control Inspector
- Uploads one fruit image.
- Reviews the predicted fruit type and visible quality category.
- Confirms, corrects, or rejects the prediction when necessary.

### Secondary user — Warehouse / Quality Manager
- Reviews inspection outcomes and aggregate statistics in a later release.
- Uses results as supporting information for operational decisions.

### System administrator
- Maintains application configuration and approved model versions in a later release.

## 4. Intended workflow

1. Inspector selects or captures an image containing one target fruit.
2. Application validates the file and image.
3. Inference pipeline applies the same preprocessing used during model validation.
4. Model predicts fruit type and visible quality class.
5. Application displays the prediction and confidence information.
6. If confidence is below a validation-derived threshold, the result is marked `review_required`.
7. Inspector makes the final operational decision.

## 5. Product scope — MVP

### In scope
- One target fruit per image.
- Fruit-type image classification for only the fruit types supported by the approved training data.
- Visible external quality classification with project classes `GOOD`, `MIXED`, and `BAD`.
- Image upload through a web application.
- Input validation and clear error responses.
- Prediction result with confidence information and a human-review flag.

### Out of scope
- Multiple fruit instances in one image.
- Object detection, instance segmentation, or pixel-level defect localization.
- Internal rot, taste, nutritional value, chemical composition, pesticide residue, or food-safety certification.
- Maturity/ripeness measurement unless separately specified and labelled.
- Automatic conveyor-belt control or robotic sorting.
- Real-time video processing.
- Automatic purchase, pricing, or export-grade decisions.

## 6. Quality label definitions — project-level proposal

The chosen labels must refer to **one target fruit**, not a mixture of multiple fruit objects:

- `GOOD`: no obvious visible external defect under the approved inspection rubric.
- `MIXED`: a single fruit shows a borderline/intermediate or mixed visible external condition; the exact defect and severity rubric must be agreed with a domain expert before annotation.
- `BAD`: obvious significant visible deterioration or damage under the approved inspection rubric.

These are proposed operational definitions for this project, not a claim that they are an official agricultural grading standard. A qualified quality-control specialist must approve examples and boundary cases before the labels are frozen.

## 7. Success definition

The MVP is successful when it can reliably process valid single-fruit images from its supported classes, return a documented prediction contract, identify uncertain inputs for human review, and demonstrate performance on a leakage-free test set that represents the intended use case. Business value must later be verified in a pilot with warehouse inspectors.
