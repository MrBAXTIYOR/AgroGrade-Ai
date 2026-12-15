# AgroGrade AI — Remaining Tasks Completed

**Date:** 2026-12-15
**Project:** `D:\Programming field\Ai\real projects\AgroGrade AI`

## 1. Initial audit

The existing implementation was inspected before editing. The FastAPI/React layout and
pretrained model were retained. `models/best_model.pth` was confirmed as a direct
state dictionary compatible with the specified `AgroGradeCNN`.

The checkpoint remained at **390,069 bytes** with its original modification timestamp
during the work. No training was run. Existing dataset images, split CSVs, `dataset.py`,
`test_dataset.py`, and notebooks were not edited.

## 2. Issues found and addressed

1. No browser-level evidence linked frontend upload to the real checkpoint prediction.
   Added verification through the integrated Playwright browser.
2. No frontend unit test framework. Added Vitest, React Testing Library, user-event, and
   jest-dom tests.
3. No configurable low-score review status. Added validated environment thresholds and
   per-head review flags in the API; UI reports which classification needs review.
4. Route preprocessing and inference ran inline on the asynchronous request path.
   Moved both operations to the worker threadpool.
5. Unexpected internal error text was returned to clients. It is now logged server-side;
   API responses use generic 500 details.
6. File reads were capped but not performed in chunks. Changed to 64 KiB bounded reads,
   with 10 MiB enforcement and explicit upload cleanup.
7. PIL intermediate resources were not all explicitly closed. Added cleanup.
8. Replacing an image was not an explicit UI action, and invalid replacement could leave
   an old file selected. Added Replace image and clear stale selection/result/error state.
9. Softmax calibration had not been evaluated. Added a validation-fitted calibration
   experiment, test-only final evaluation, metrics and reliability diagrams.

## 3. Files created or modified

### Backend

- `backend/app/core/config.py` — `.env` loading, CORS validation, review thresholds.
- `backend/app/api/routes.py` — chunked upload handling, image checks, threadpool,
  structured review response, sanitized error handling.
- `backend/app/schemas/prediction.py` — review response schema.
- `backend/app/services/preprocessing.py` — same training preprocessing with explicit
  PIL cleanup; tensor result.
- `backend/requirements.txt` — dotenv and calibration analysis dependencies.
- `backend/.env.example` — CORS and review threshold settings.
- `backend/tests/test_api.py` — review behavior, actual 413, CPU prediction and config tests.

### Frontend

- `frontend/package.json` and `frontend/package-lock.json` — test scripts/dependencies.
- `frontend/vite.config.ts` — Vitest configuration.
- `frontend/src/test/setup.ts` and `frontend/src/test/fixtures.ts`.
- `frontend/src/App.test.tsx`.
- `frontend/src/components/ImageUploader.test.tsx`.
- `frontend/src/components/PredictionResults.test.tsx`.
- `frontend/src/services/predictionService.test.ts`.
- `frontend/src/types/prediction.ts` — review response typing.
- `frontend/src/components/ImageUploader.tsx` — accessible validation, replace action.
- `frontend/src/components/PredictionResults.tsx` — review banner and score disclaimer.
- `frontend/src/App.tsx` and `frontend/src/index.css` — invalid selection cleanup and
  responsive review styling.

### Calibration outputs and documentation

- `scripts/evaluate_calibration.py`
- `reports/calibration/calibration_results.json`
- `reports/calibration/fruit_reliability.png`
- `reports/calibration/quality_reliability.png`
- `models/calibration.json` — validation candidate temperatures, explicitly not deployed.
- `docs/FINAL_AUDIT.md`
- `docs/REMAINING_TASKS_COMPLETED.md`
- Updated `README.md` and `docs/IMPLEMENTATION_REPORT.md`

The original model checkpoint was not changed. The calibration JSON is a separate
candidate file and is not read by runtime inference.

## 4. Backend test results

Command:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\backend"
python -m pytest -q
```

Observed result: **13 passed**.

Covered root and health routes, real checkpoint prediction, empty/invalid/unsupported
image handling, multipart upload above 10 MiB returning 413, CPU checkpoint loading and
prediction, model evaluation mode, and invalid threshold values.

## 5. Frontend test results

Command:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm run test
```

Observed result: **4 test files passed; 21 tests passed**.

Covered allowed and rejected image types, oversize validation, preview, remove/replace,
drag/drop, Analyze disabled/loading states, FormData request shape, API/network errors,
labels/probabilities, review messaging, and App success/error/loading integration.
Mocks are limited to frontend unit tests.

Production build:

```powershell
npm run build
```

Observed: TypeScript compile and Vite production build passed.

## 6. Browser E2E results — real model, no mocked prediction

The Vite page at `http://127.0.0.1:5173` sent real multipart requests to FastAPI at
`http://127.0.0.1:8010`. Both servers were live and the API health response reported a
loaded model on CUDA.

### Successful prediction and result rendering

Real input:

```text
data\Bad Quality_Fruits\Apple_Bad\IMG20200728175856.jpg
```

Observed HTTP **200**, filename displayed by backend:

- Fruit: `lime`, score `0.379602313041687`
- Quality: `bad`, score `0.8157832026481628`
- Device: `cuda`
- Review: required for fruit classification only
- UI displayed both result cards, all fruit/quality probabilities, score disclaimer and
  **Manual review recommended** warning.

### Image replacement, removal, empty/error cases

Replacement real input:

```text
data\Bad Quality_Fruits\Pomegranate_Bad\IMG_20190822_085106.jpg
```

Observed HTTP **200**, Fruit `pomegranate`, Quality `bad`. Remove cleared preview and
disabled Analyze.

| Input | Observed result |
|---|---|
| Empty JPEG | HTTP 400 — “The uploaded file is empty” |
| Unsupported GIF | Frontend validation message; invalid replacement clears prior selection |
| Corrupt JPEG | HTTP 400 — “Invalid or corrupted image” |
| 10 MiB + 1 byte JPEG | Frontend rejects with 10 MB message; backend API test independently confirms HTTP 413 |

Responsive check at a 390 px viewport found a single result column and no horizontal
overflow. Analyze was disabled before a file was selected.

## 7. Dataset integrity and device status

`python test_dataset.py` passed on all **1,800** existing images:

- Train: 1,260
- Validation: 270
- Test: 270

Real browser/API inference used **CUDA**. A separate automated backend test forced
`ModelService` to CPU and successfully loaded the checkpoint and produced a prediction.

## 8. Human-review implementation

Backend settings:

```text
FRUIT_REVIEW_THRESHOLD=0.60
QUALITY_REVIEW_THRESHOLD=0.60
```

Values can be configured from `backend\.env` or process environment. Invalid, non-finite,
or out-of-range values fail at startup/config loading. These thresholds are provisional,
not clinically or scientifically validated standards.

The response contains `review.required`, `fruit_review_required`,
`quality_review_required`, and reason text. A low score never changes the predicted
label. The UI shows **Manual review recommended**, names the affected classification(s),
and explains that scores are advisory and not calibrated probabilities.

## 9. Calibration experiment

Command:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
python scripts\evaluate_calibration.py
```

The script fitted separate temperatures on the validation split only, then calculated a
final test evaluation. It calculated accuracy, NLL, multiclass Brier score and 15-bin
ECE for each head and wrote fruit/quality reliability diagrams.

Validation results improved for all calibration metrics:

- Fruit T=`0.8164`: NLL `0.6810 → 0.6694`; Brier `0.3428 → 0.3367`; ECE `0.0596 → 0.0441`.
- Quality T=`1.0759`: NLL `0.3983 → 0.3971`; Brier `0.2152 → 0.2147`; ECE `0.0371 → 0.0365`.

On the held-out test split, all calibration metrics worsened for both heads:

- Fruit NLL `0.8453 → 0.8636`; Brier `0.4125 → 0.4155`; ECE `0.0653 → 0.0726`.
- Quality NLL `0.3275 → 0.3316`; Brier `0.1688 → 0.1710`; ECE `0.0512 → 0.0680`.

**Calibration was not deployed.** The API still returns original softmax scores. The
candidate temperatures are saved separately in `models\calibration.json` with
`deployed: false`. The original checkpoint and reported test accuracies remain unchanged.

## 10. Security and reliability improvements

- Read uploads in bounded 64 KiB chunks and stop at 10 MiB + 1 byte.
- Check actual Pillow-decoded format rather than trusting filename/MIME.
- Reject invalid/corrupt formats, oversized dimensions, and pixel counts.
- Handle Pillow decompression-bomb exceptions.
- Close `UploadFile` and PIL image resources.
- Run preprocessing and model forward pass outside the async event loop.
- Log unexpected details on the server and avoid returning exception internals to users.
- Validate CORS origins and review threshold configuration.
- No uploaded image is persisted by this application.

**Deployment note:** FastAPI/Starlette parses multipart form data before the route receives
`UploadFile`; for a public service, also set an overall request-body limit at the ingress
or reverse proxy to limit temporary-file spooling.

## 11. Remaining limitations

- Temperature scaling is not deployed because held-out test calibration regressed.
- Human-review thresholds are provisional and need domain review.
- Scores are not calibrated and are not quality certification.
- Reverse-proxy request-size controls and production load testing are not configured.
- Object detection/bounding boxes, databases, authentication, Docker and admin UI remain
  outside MVP scope.

## 12. PowerShell setup and run commands

Use the existing project environment or create one as appropriate:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
.\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Backend terminal:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\backend"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

Frontend terminal:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm install
Copy-Item .env.example .env
npm run dev
```

Verification:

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
