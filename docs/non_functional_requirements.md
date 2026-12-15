# Non-Functional Requirements

| ID | Area | Requirement | Verification |
|---|---|---|---|
| NFR-01 | Reliability | Invalid input must not crash the service. | API negative tests. |
| NFR-02 | Performance | Measure p50/p95 inference latency on the target machine and CPU/GPU configurations. Set an SLA only after benchmarking. | Repeatable benchmark report. |
| NFR-03 | Reproducibility | Record code version, config, seed, dataset version, and model checkpoint for each experiment. | Experiment metadata exists. |
| NFR-04 | Data integrity | Raw source data is immutable; all transformations create derived artifacts. | Directory and pipeline review. |
| NFR-05 | Maintainability | Separate data, model, training, inference, API, and UI concerns. | Code review and project structure. |
| NFR-06 | Security | Validate file content and size; generate server-side filenames; do not trust user-supplied paths. | Upload security tests. |
| NFR-07 | Observability | Log request ID, model version, latency, validation outcome, and error category without exposing sensitive data. | Log inspection. |
| NFR-08 | Calibration | Confidence threshold must be selected using validation data and assessed for calibration. | Calibration and threshold report. |
| NFR-09 | Generalization | Evaluate on an external set representative of target warehouse conditions. | External evaluation report. |
| NFR-10 | Accessibility/usability | Prediction, review status, and error messages must be clear to an inspector. | User walkthrough. |
| NFR-11 | Portability | Application can be built and run using documented environment/deployment steps. | Clean Docker build and run. |
| NFR-12 | Versioning | Model artifacts and inference preprocessing configuration are versioned together. | Model metadata and release record. |

## Performance policy

Do not promise a fixed latency or production SLA during Phase 1. First measure the selected model on the actual target hardware, including the user's GTX 1650 4 GB development GPU where relevant, and separately benchmark CPU inference if CPU deployment is expected.
