# AgroGrade AI

## Implementation report

Loyiha bo‘yicha to‘liq bajarilgan ishlar, o‘zgartirilgan va yaratilgan fayllar, test natijalari,
real model prediction, ishga tushirish holati hamda qolgan cheklovlar
[IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md) hujjatida batafsil bayon etilgan.
Model xatolari, ResNet18 tajribalari va validatsiya/test taqqoslash:
[MODEL_IMPROVEMENT_REPORT.md](docs/MODEL_IMPROVEMENT_REPORT.md).
Follow-up audit, browser E2E, frontend tests, review thresholds va calibration tajribasi:
[FINAL_AUDIT.md](docs/FINAL_AUDIT.md) va
[REMAINING_TASKS_COMPLETED.md](docs/REMAINING_TASKS_COMPLETED.md).

AgroGrade AI is a full-stack fruit image classification application. Its selected
pretrained ResNet18 model returns two independent predictions:

- Fruit type: apple, banana, guava, lime, orange, or pomegranate
- Quality: good, mixed, or bad

The legacy CNN checkpoint at `models/best_model.pth` remains available; this task did not
overwrite it. The API defaults to
`models/resnet18_best.pth`; the legacy CNN remains selectable.
Predictions are advisory and are not calibrated quality-certification grades.

## Architecture

```text
React + Vite + TypeScript
        |
        | multipart/form-data
        v
FastAPI (/api/v1/predict)
        |
        v
Pillow validation + shared inference preprocessing
        |
        v
ResNet18MultiTask (shared backbone, selected checkpoint)
        |
        +--> Fruit softmax
        +--> Quality softmax
```

Backend modules are located in `backend/app`. Frontend modules are located in
`frontend/src`.

## Backend setup

Requires Python 3.10 or newer and the existing project virtual environment, or a new
environment.

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

The backend loads `backend\.env` when present. By default it uses the ResNet18
architecture and `models/resnet18_best.pth`. Set `MODEL_ARCHITECTURE=cnn` and
`MODEL_CHECKPOINT_PATH=models/best_model.pth` to use the preserved baseline. Environment
variables configure model loading, CORS, and provisional human-review thresholds:

```text
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
FRUIT_REVIEW_THRESHOLD=0.60
QUALITY_REVIEW_THRESHOLD=0.60
MODEL_ARCHITECTURE=resnet18
MODEL_CHECKPOINT_PATH=models/resnet18_best.pth
```

Thresholds must be finite values from `0` to `1`. They are provisional operational
settings, not validated grading standards. A score below its threshold marks the
corresponding prediction for human review without changing the predicted label.

Run the API:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\backend"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

API documentation:

- Swagger UI: `http://127.0.0.1:8010/docs`
- Health: `http://127.0.0.1:8010/health`
- Root: `http://127.0.0.1:8010/`

## Frontend setup

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm install
Copy-Item .env.example .env
npm run dev
```

Open `http://localhost:5173`.

`VITE_API_BASE_URL` controls the API address:

```text
VITE_API_BASE_URL=http://127.0.0.1:8010
```

## API usage

Send a JPEG, PNG, or WebP image as multipart form data:

```powershell
curl.exe -F "file=@D:\Programming field\Ai\real projects\AgroGrade AI\data\Bad Quality_Fruits\Apple_Bad\IMG20200728175856.jpg" http://127.0.0.1:8010/api/v1/predict
```

The endpoint rejects empty uploads, files above 10 MB, unsupported formats, corrupted
images, and excessively large image dimensions.

## Testing

Backend:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\backend"
python -m pytest -q
```

Frontend production build:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm run build
```

Frontend automated tests:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm run test
npm run test:watch
```

Existing dataset integrity test:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
python test_dataset.py
```

Calibration experiment (fits separate temperatures on the validation split, evaluates on
the test split, and writes metrics and reliability diagrams under `reports\calibration`):

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
python scripts\evaluate_calibration.py
```

The experiment does not modify model weights and does not apply calibration in the API.
See [calibration results](reports/calibration/calibration_results.json).

### Browser end-to-end verification

Start the backend and frontend in separate PowerShell terminals, then use a browser to:

1. Select an existing dataset image and confirm its preview.
2. Click **Analyze image** and verify fruit and quality cards, probability rows, device,
   and any review warning.
3. Replace and remove the selected image; confirm Analyze is disabled after removal.
4. Try an empty image, a corrupted image, an unsupported format, and a file above 10 MB.

The latest real browser run and HTTP results are recorded in
[REMAINING_TASKS_COMPLETED.md](docs/REMAINING_TASKS_COMPLETED.md). The invalid-format and
oversized image checks are rejected in the frontend; the backend independently enforces
the upload limit and image validity.

## Preprocessing

Inference uses the same preprocessing pattern as dataset loading:

1. Correct EXIF orientation.
2. Convert to RGB.
3. Preserve aspect ratio using scale
   `min(target_width / original_width, target_height / original_height)`.
4. Resize with PIL Lanczos.
5. Center on a 256 x 256 black canvas.
6. Convert to float32 and divide pixel values by 255.
7. Create a `[1, 3, 256, 256]` tensor.
8. For ResNet18, apply ImageNet channel normalization (mean `[0.485, 0.456, 0.406]`,
   std `[0.229, 0.224, 0.225]`) before inference.

No inference augmentation is applied. The legacy CNN path uses the raw `[0, 1]` tensor.

## Human review and scores

The API keeps the model's original labels and softmax scores. If a score falls below its
configured threshold, the UI shows **Manual review recommended** and identifies the
fruit, quality, or both. The displayed scores are not calibrated probabilities, and the
application does not certify fruit quality.

## Common errors

- **Checkpoint not found:** Confirm the selected checkpoint exists in `models/` and
  matches `MODEL_ARCHITECTURE`.
- **Model loading error:** Confirm the checkpoint is a compatible state dictionary.
- **CORS error:** Add the frontend origin to `CORS_ORIGINS`.
- **Frontend cannot connect:** Confirm the backend is running on port 8010 and
  `VITE_API_BASE_URL` is correct.
- **Upload rejected:** Use JPEG, PNG, or WebP under 10 MB.

## Scope

This MVP does not perform object detection, bounding-box drawing, database storage,
authentication, or image retention.
