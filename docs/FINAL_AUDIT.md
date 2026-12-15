# AgroGrade AI — Final Source and Runtime Audit

**Audit date:** 2026-12-15
**Scope:** Existing backend, frontend, model loading, preprocessing, upload handling,
configuration, tests, documentation, and live browser integration.

## Status key

- **PASS** — inspected and verified through source review or a named test.
- **NEEDS IMPROVEMENT** — works for this local MVP, with a specific remaining hardening
  item recorded.
- **NOT IMPLEMENTED** — intentionally outside the current MVP or not part of this audit.
- **BLOCKED** — could not be verified because of an environment limitation.

## Initial findings and fixes

| Finding in the initial source | Status | Action |
|---|---|---|
| Model architecture matched checkpoint; checkpoint is a direct state dictionary | PASS | Preserved architecture and checkpoint; no training was run |
| Startup lifespan creates and loads one model service | PASS | Kept startup lifecycle |
| CUDA selected when available; CPU selection path exists | PASS | Added an actual CPU load-and-predict test |
| `eval()` and `inference_mode()` are used | PASS | Verified in model service |
| Preprocessing follows the dataset resize/padding/scaling rules | PASS | Kept EXIF, RGB, LANCZOS, black pad, float32 `/255`, NCHW shape |
| Upload file limit was already capped in `read`, but not read in chunks | NEEDS IMPROVEMENT → PASS | Changed to 64 KiB reads and enforced 10 MiB during accumulation |
| Image size/pixel limits existed | PASS | Retained and handles Pillow decompression-bomb exceptions |
| PIL intermediate images did not all have explicit close calls | NEEDS IMPROVEMENT → PASS | Explicitly closes source-derived, resized, and canvas images |
| Synchronous preprocessing/inference ran from an async route | NEEDS IMPROVEMENT → PASS | Uses Starlette threadpool helpers |
| Unexpected exception text was returned to API users | NEEDS IMPROVEMENT → PASS | Logs stack details server-side and returns generic 500 details |
| Review threshold UI/configuration was missing | NEEDS IMPROVEMENT → PASS | Added environment thresholds, response review object and conditional warning |
| CORS was environment-configurable, but a `.env` file was not loaded | NEEDS IMPROVEMENT → PASS | Loads `backend\.env` and validates origin syntax |
| Frontend tests and real browser-to-API evidence were missing | NEEDS IMPROVEMENT → PASS | Added 21 frontend tests and ran actual browser E2E against the real API/model |
| No replacement action existed while a preview was shown | NEEDS IMPROVEMENT → PASS | Added Replace image action |
| Invalid replacement could leave stale selection/results visible | NEEDS IMPROVEMENT → PASS | Clears prior selection, result and server error on invalid replacement |

## Backend audit

| Check | Status | Evidence |
|---|---|---|
| Model loaded at application startup, not per prediction | PASS | FastAPI lifespan and `ModelService.load()` |
| Checkpoint keys/shapes match `AgroGradeCNN` | PASS | Checkpoint state dictionary inspected; real load succeeds |
| Model moved to selected device and set to eval | PASS | `ModelService.load()`; CUDA health response |
| Inference uses `torch.inference_mode()` | PASS | `ModelService.predict()` source |
| Tensor and logits are handled for selected device/JSON | PASS | Tensor sent to device; result arrays copied to CPU Python floats |
| CPU fallback | PASS | Test loads checkpoint and performs real CPU prediction |
| Preprocessing matches `dataset.py` | PASS | EXIF transpose, RGB, scale, rounded dimensions, centered black 256 canvas, PIL Lanczos, float32 `/255`, NCHW |
| Upload size is limited to 10 MiB | PASS | 64 KiB chunk accumulation; API test with 10 MiB + 1 byte returns 413 |
| Supported format checked from decoded Pillow format | PASS | JPEG, PNG, WebP accepted; GIF rejected |
| Corrupt/empty uploads rejected | PASS | API and browser tests return useful 400 messages |
| Dimensions/pixel count checked before processing | PASS | Per-dimension 10,000 and total 40 million pixel limits |
| Pillow resources closed | PASS | Upload closed in `finally`; image intermediates explicitly closed |
| Async event loop not occupied by decode/inference | PASS | Both operations run through `run_in_threadpool` |
| No checkpoint or uploaded-image persistence | PASS | Checkpoint opened read-only; endpoint does not save images |
| CORS settings | PASS | Exact development defaults and validated `CORS_ORIGINS` |
| Threshold settings | PASS | Defaults 0.60, `.env`/environment override, finite `[0,1]` validation |
| Error details | PASS | Expected 400/413/415 messages; unexpected internal details are logged, not returned |
| Production ingress request-size cap | NEEDS IMPROVEMENT | Starlette parses multipart before endpoint validation and may spool uploads to a temporary file. For a public deployment, also enforce the request-body limit at the reverse proxy/ASGI ingress. |

The application does not add a custom concurrency semaphore; the model is in evaluation
mode and inference runs in a worker thread. Production throughput/load testing was not
part of this local MVP audit.

## Frontend audit

| Check | Status | Evidence |
|---|---|---|
| JPG, PNG, WebP upload selection | PASS | `ImageUploader` and frontend tests |
| Drag-and-drop | PASS | Component handler and unit test |
| Preview, remove and replace | PASS | Browser interaction and component/App tests |
| Analyze disabled with no selection or after remove | PASS | Browser E2E and frontend tests |
| Loading state and disabled Analyze while pending | PASS | App unit test with a deferred API promise |
| API base URL from environment | PASS | `VITE_API_BASE_URL` in the API service |
| Real multipart field named `file` | PASS | Service unit test; browser request reaches FastAPI |
| API response rendered without fabricated result | PASS | Browser result equals the real API JSON |
| Server/network/client validation errors | PASS | Service and App unit tests; browser tests |
| Review warning and affected classification label | PASS | Frontend tests and real API browser output |
| Responsive layout | PASS | Browser at 390 px: single result column and no horizontal overflow |
| Frontend unit test suite | PASS | 21 tests across 4 test files |
| Production frontend build | PASS | `npm run build` |

## Browser end-to-end verification

Tested through the integrated Playwright browser with the local Vite application and live
FastAPI server. Files were selected from the existing dataset; the dataset files were not
changed.

### Real prediction 1

File: `data\Bad Quality_Fruits\Apple_Bad\IMG20200728175856.jpg`

- Browser sent multipart request to `/api/v1/predict`.
- HTTP status: **200**
- Fruit card: **Lime**, softmax score `0.379602313041687` (displayed as `38.0%`)
- Quality card: **Bad Quality**, softmax score `0.8157832026481628` (displayed as `81.6%`)
- Browser displayed both probability breakdowns and `Running on cuda`.
- Review object flagged fruit classification only; UI displayed **Manual review recommended**.

### Real replacement prediction

File: `data\Bad Quality_Fruits\Pomegranate_Bad\IMG_20190822_085106.jpg`

- Replacement upload returned HTTP **200**.
- Fruit: **Pomegranate**, score `0.4203823208808899`.
- Quality: **Bad Quality**, score `0.9238319993019104`.
- Remove action cleared preview and disabled Analyze.

### Invalid upload cases

| Case | Browser/API outcome |
|---|---|
| Empty JPEG | API HTTP 400, `The uploaded file is empty` |
| Unsupported GIF | Rejected by frontend with `Please choose a JPG, PNG, or WebP image.` |
| Corrupted JPEG | API HTTP 400, `Invalid or corrupted image` |
| Above-10-MiB JPEG | Frontend displayed the 10 MB validation message; backend independently tested to return HTTP 413 |

No page crash occurred. Expected HTTP 400 responses were observed for invalid uploads.

## Calibration result summary

The experiment is implemented in [evaluate_calibration.py](../scripts/evaluate_calibration.py).
Separate temperature parameters were fit on the **validation split only**. Reliability
diagrams use validation data. The test split was only evaluated after fitting; it was not
used to select the temperatures.

### Validation metrics

| Head | T | Measure | Original | Temperature-scaled |
|---|---:|---|---:|---:|
| Fruit | 0.8164 | Accuracy | 0.7444 | 0.7444 |
| Fruit | 0.8164 | NLL | 0.6810 | 0.6694 |
| Fruit | 0.8164 | Multiclass Brier | 0.3428 | 0.3367 |
| Fruit | 0.8164 | ECE (15 bins) | 0.0596 | 0.0441 |
| Quality | 1.0759 | Accuracy | 0.8407 | 0.8407 |
| Quality | 1.0759 | NLL | 0.3983 | 0.3971 |
| Quality | 1.0759 | Multiclass Brier | 0.2152 | 0.2147 |
| Quality | 1.0759 | ECE (15 bins) | 0.0371 | 0.0365 |

### Held-out test evaluation

| Head | Measure | Original | Temperature-scaled |
|---|---|---:|---:|
| Fruit | Accuracy | 0.6704 | 0.6704 |
| Fruit | NLL | 0.8453 | 0.8636 |
| Fruit | Multiclass Brier | 0.4125 | 0.4155 |
| Fruit | ECE (15 bins) | 0.0653 | 0.0726 |
| Quality | Accuracy | 0.8926 | 0.8926 |
| Quality | NLL | 0.3275 | 0.3316 |
| Quality | Multiclass Brier | 0.1688 | 0.1710 |
| Quality | ECE (15 bins) | 0.0512 | 0.0680 |

**Decision:** Although all four calibration metrics improved on validation for each head,
all three calibration metrics (NLL, Brier and ECE) worsened on the held-out test split
for both heads. Therefore temperature scaling is **not deployed** and API scores remain
the original softmax outputs. Candidate temperatures are stored separately in
`models\calibration.json` with `deployed: false`. The model checkpoint is unchanged.

Machine-readable results and plots:

- [calibration_results.json](../reports/calibration/calibration_results.json)
- [Fruit reliability diagram](../reports/calibration/fruit_reliability.png)
- [Quality reliability diagram](../reports/calibration/quality_reliability.png)

The pre-existing test accuracy results remain unchanged: fruit `67.04%`, quality `89.26%`.

## Intentionally not implemented / out of scope

- **NOT IMPLEMENTED:** object detection, bounding boxes, multiple-fruit localization.
- **NOT IMPLEMENTED:** database/image retention, authentication, Redis, Docker, admin dashboard.
- **NOT IMPLEMENTED:** calibrated score deployment; held-out results do not support it.
- **NOT IMPLEMENTED:** production reverse-proxy configuration or load testing.
- **BLOCKED:** none of the requested local backend/frontend/dataset/browser checks.

## Final commands observed

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\backend"
python -m pytest -q

Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm run test
npm run build

Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
python test_dataset.py
python scripts\evaluate_calibration.py
```
