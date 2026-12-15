# AgroGrade AI — Implementation Report

**Report date:** 2026-12-15
**Project root:** `D:\Programming field\Ai\real projects\AgroGrade AI`
**Task:** Existing pretrained checkpointdan foydalangan holda to‘liq ishlaydigan
full-stack fruit classification va quality inspection web application yaratish

## 1. Executive summary

AgroGrade AI MVP muvaffaqiyatli ishlab chiqildi.

Tizim quyidagi real flow bo‘yicha ishlaydi:

```text
Foydalanuvchi
    |
    v
React image uploader
    |
    | POST multipart/form-data
    v
FastAPI prediction endpoint
    |
    v
Pillow image validation va preprocessing
    |
    v
AgroGradeCNN model
    |
    +--> Fruit softmax classification
    |
    +--> Quality softmax classification
    |
    v
JSON result
    |
    v
React fruit va quality result cards
```

Asosiy natijalar:

- FastAPI backend ishlayapti va model checkpointni startup vaqtida yuklayapti.
- `GET /`, `GET /health` va `POST /api/v1/predict` endpointlari mavjud.
- React + Vite + TypeScript frontend professional responsive dashboard sifatida yaratildi.
- Rasm upload, drag-and-drop, preview, remove, loading va xatolik holatlari qo‘shildi.
- Mavjud `models/best_model.pth` checkpointidan foydalanildi; model qayta train qilinmadi.
- Inference preprocessing training pipeline bilan bir xil formatga keltirildi.
- CUDA mavjud bo‘lgani sababli real backend tekshiruvda model GPU’da ishladi.
- Backend testlari va frontend build o‘tdi.
- Mavjud 1800 ta dataset tasviri uchun integrity test o‘tdi.
- Backend va frontend dev serverlari ishga tushirildi.

## 2. Existing project audit

Implementatsiyadan oldin loyiha quyidagi holatda tekshirildi:

- Project root aniqlandi.
- Mavjud `dataset.py` va `test_dataset.py` saqlab qolindi.
- Dataset, split CSV fayllari va notebooklar o‘zgartirilmaydi deb belgilandi.
- `models/best_model.pth` mavjudligi va checkpoint formati tekshirildi.
- Python va Node.js muhitlari tekshirildi.
- PyTorch, CUDA, FastAPI, Pillow, pytest, React va Vite dependencylari tekshirildi.

### 2.1. Mavjud checkpoint

Checkpoint `torch.load(..., weights_only=True)` orqali tekshirildi.

Checkpoint direct `state_dict` ekanligi aniqlandi. U quyidagi model parameters kalitlarini
o‘z ichiga oladi:

- `features.0.weight`
- `features.1.running_mean`
- `features.4.weight`
- `features.8.weight`
- `fruit_classifier.weight`
- `quality_classifier.weight`
- `quality_classifier.bias`

Checkpointning shakli berilgan `AgroGradeCNN` architecture bilan mos keladi.

### 2.2. Runtime audit

Tekshiruv vaqtidagi asosiy runtime ma’lumotlari:

- PyTorch: `2.15.0+cu132`
- CUDA available: `true`
- PIL: `13.0.0`
- FastAPI: `0.162.0`
- Node.js: `24.13.1`
- npm: frontend dependencylarni o‘rnatish uchun ishlatildi

## 3. Changes made

Quyidagi mavjud training/dataset fayllariga o‘zgartirish kiritilmadi:

- `dataset.py`
- `test_dataset.py`
- `models/best_model.pth`
- `data/` ichidagi original rasmlar
- `data/manifests/data_manifest.csv`
- `data/splits/train.csv`
- `data/splits/validation.csv`
- `data/splits/test.csv`
- `notebooks/dataloader.ipynb`

Faqat yangi application, test, frontend va documentation fayllari qo‘shildi.

## 4. Backend architecture

Backend quyidagi strukturada tashkil qilindi:

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── prediction.py
│   └── services/
│       ├── __init__.py
│       ├── model_service.py
│       └── preprocessing.py
├── tests/
│   └── test_api.py
├── requirements.txt
└── .env.example
```

### 4.1. Application startup

[main.py](../backend/app/main.py) FastAPI lifespan context manageridan foydalanadi.

Startup vaqtida:

1. `ModelService` instance yaratiladi.
2. Project rootga nisbatan checkpoint manzili aniqlanadi.
3. Device tanlanadi: CUDA mavjud bo‘lsa `cuda`, aks holda `cpu`.
4. `AgroGradeCNN` instance yaratiladi.
5. Checkpoint `load_state_dict()` orqali yuklanadi.
6. Model tanlangan devicega ko‘chiriladi.
7. `model.eval()` chaqiriladi.
8. Model service application state’ga joylanadi.

Natijada model har bir HTTP requestda qayta yuklanmaydi.

### 4.2. Configuration

[config.py](../backend/app/core/config.py) quyidagilarni boshqaradi:

- Project root
- Checkpoint path
- Maksimal upload hajmi
- Maksimal image dimensions
- Maksimal pixel count
- Ruxsat berilgan formatlar
- CORS originlar

Default CORS originlari:

- `http://localhost:5173`
- `http://127.0.0.1:5173`

`CORS_ORIGINS` environment variable orqali qo‘shimcha yoki custom originlar
vergul bilan ajratilgan tarzda berilishi mumkin.

### 4.3. Model architecture

[model_service.py](../backend/app/services/model_service.py) checkpoint architecture bilan
to‘liq mos keladigan `AgroGradeCNN` sinfini o‘z ichiga oladi.

Architecture tarkibi:

- Conv2d 3 → 32
- BatchNorm2d
- ReLU
- MaxPool2d
- Conv2d 32 → 64
- BatchNorm2d
- ReLU
- MaxPool2d
- Conv2d 64 → 128
- BatchNorm2d
- ReLU
- MaxPool2d
- AdaptiveAvgPool2d 1 × 1
- Fruit Linear 128 → 6
- Quality Linear 128 → 3

Fruit sinflari:

```text
apple
banana
guava
lime
orange
pomegranate
```

Quality sinflari:

```text
good
mixed
bad
```

Inference uchun `torch.inference_mode()` ishlatiladi.
Fruit va quality uchun alohida softmax hisoblanadi.

### 4.4. Preprocessing

[preprocessing.py](../backend/app/services/preprocessing.py) quyidagi ketma-ketlikni
training pipeline bilan bir xil bajaradi:

1. EXIF orientation correction uchun `ImageOps.exif_transpose()`.
2. Rasmni RGB formatga o‘tkazish.
3. 256 × 256 uchun aspect-ratio scale hisoblash.
4. PIL `LANCZOS` bilan resize.
5. 256 × 256 o‘lchamli qora canvas yaratish.
6. Resized rasmni canvas markaziga joylash.
7. NumPy arrayga o‘tkazish.
8. Float32 formatga o‘tkazish.
9. Pixel qiymatlarini `255.0` ga bo‘lish.
10. NCHW tensor shape `[1, 3, 256, 256]` yaratish.

Normalization qo‘shilmadi.
Inference augmentation qo‘shilmadi.

Mavjud `dataset.py`dagi training preprocessing bilan bir xil resize, padding, RGB va
float range qoidalari saqlangan.

### 4.5. API endpoints

#### `GET /`

API nomi, qisqa description va Swagger manzilini qaytaradi.

Namuna:

```json
{
  "name": "AgroGrade AI",
  "description": "Fruit type and quality image classification API",
  "docs": "/docs"
}
```

#### `GET /health`

Health ma’lumotini qaytaradi:

- API status
- Model loaded status
- Selected device
- CUDA availability

Real tekshiruv natijasi:

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cuda",
  "cuda_available": true
}
```

#### `POST /api/v1/predict`

Multipart `file` field orqali rasm qabul qiladi.

Tekshiruvlar:

- Fayl yuborilganini tekshirish.
- Bo‘sh uploadni rad etish.
- Maksimal hajmni tekshirish: 10 MB.
- Pillow orqali haqiqiy image formatini tekshirish.
- JPEG, PNG, WebP formatlarini qabul qilish.
- Buzilgan yoki noto‘g‘ri rasmni rad etish.
- Image width va height chegarasini tekshirish.
- Jami pixel count chegarasini tekshirish.
- Preprocessing va inference xatolarini handle qilish.

Successful response:

```json
{
  "success": true,
  "filename": "IMG20200728175856.jpg",
  "prediction": {
    "fruit": {
      "label": "lime",
      "confidence": 0.379602313041687,
      "probabilities": {
        "apple": 0.06410479545593262,
        "banana": 0.13696612417697906,
        "guava": 0.13933248817920685,
        "lime": 0.379602313041687,
        "orange": 0.04771285131573677,
        "pomegranate": 0.2322813719511032
      }
    },
    "quality": {
      "label": "bad",
      "confidence": 0.8157832026481628,
      "probabilities": {
        "good": 0.0850248783826828,
        "mixed": 0.09919195622205734,
        "bad": 0.8157832026481628
      }
    }
  },
  "device": "cuda"
}
```

Bu natija real checkpoint inference natijasi bo‘lib, hardcoded yoki mock response emas.

### 4.6. Error handling

Quyidagi holatlar alohida HTTP statuslar bilan boshqariladi:

| Holat | Status |
|---|---:|
| Fayl yuborilmagan | 400 |
| Bo‘sh fayl | 400 |
| Noto‘g‘ri yoki buzilgan rasm | 400 |
| Ruxsat etilmagan format | 415 |
| 10 MB dan katta fayl | 413 |
| Image dimension limitdan oshgan | 400 |
| Checkpoint topilmagan | 500 |
| Checkpoint loading xatosi | 500 |
| Preprocessing xatosi | 500 |
| Inference xatosi | 500 |

Frontendga tushunarli xatolik matni beriladi.

## 5. Backend dependencies

[backend/requirements.txt](../backend/requirements.txt) quyidagi asosiy dependencieslarni
o‘z ichiga oladi:

- fastapi
- uvicorn
- python-multipart
- Pillow
- torch
- numpy
- pytest
- httpx

Keraksiz database, Redis, Docker, authentication yoki admin framework qo‘shilmadi.

## 6. Frontend architecture

Frontend React + Vite + TypeScript asosida quyidagicha tashkil qilindi:

```text
frontend/
├── src/
│   ├── components/
│   │   ├── Header.tsx
│   │   ├── ImageUploader.tsx
│   │   ├── PredictionResults.tsx
│   │   ├── FruitResultCard.tsx
│   │   └── QualityResultCard.tsx
│   ├── services/
│   │   └── predictionService.ts
│   ├── types/
│   │   └── prediction.ts
│   ├── App.tsx
│   ├── main.tsx
│   └── index.css
├── .env.example
├── package.json
├── tsconfig.json
├── tsconfig.app.json
└── vite.config.ts
```

### 6.1. Header

Header tarkibida:

- AgroGrade AI brand va logo mark
- Dashboard navigation
- About/model information link
- Mobile ekranlar uchun moslashtirilgan layout

### 6.2. Image uploader

`ImageUploader` komponenti quyidagilarni bajaradi:

- Drag-and-drop
- Browse image tugmasi
- JPG, PNG, WebP accept
- Maksimal 10 MB client-side validation
- Tanlangan rasmni browser Object URL orqali preview qilish
- Rasmni remove qilish
- Analyze tugmasini rasm tanlanguncha disabled qilish
- Analyze vaqtida loading va spinner ko‘rsatish

Frontendda ham format va hajm tekshiriladi. Backendda esa bu validatsiyalar qayta
tekshiriladi.

### 6.3. Prediction results

`PredictionResults` ikkita alohida cardni ko‘rsatadi:

#### Fruit result card

- Fruit label
- Fruit icon yoki fallback visual
- Confidence percentage
- Barcha 6 fruit probability qiymati

#### Quality result card

- Good Quality
- Mixed Quality
- Bad Quality
- Confidence percentage
- Barcha 3 quality probability qiymati

Label formatting:

```text
pomegranate -> Pomegranate
good         -> Good Quality
mixed        -> Mixed Quality
bad          -> Bad Quality
```

Quality ranglari UI uchun ishlatiladi:

- Good: yashil
- Mixed: sariq/orange
- Bad: qizil

Model qiymatlari frontendda o‘zgartirilmaydi.

### 6.4. API service

[predictionService.ts](../frontend/src/services/predictionService.ts) yagona API base URL
manbai hisoblanadi.

Environment variable:

```text
VITE_API_BASE_URL=http://127.0.0.1:8010
```

Service `FormData` yaratadi, `file` fieldga tanlangan rasmni qo‘yadi va backendga
`POST /api/v1/predict` request yuboradi.

Backend response xatosi bo‘lsa, FastAPI `detail` qiymati frontendga tushunarli error
message sifatida chiqariladi.

### 6.5. Responsive design

CSS breakpointlar qo‘shildi:

- Desktop layout
- Tablet layout
- Mobile layout
- Kichik mobile layout

Result cards mobile ekranda bitta ustun bo‘ladi.
Header, hero, uploader, result grid va model information section responsivedir.

## 7. Testing

### 7.1. Backend tests

[test_api.py](../backend/tests/test_api.py) orqali quyidagilar tekshirildi:

- Root endpoint
- Health endpoint
- Valid image prediction
- Empty upload
- Invalid image
- Unsupported GIF format
- Oversized content handling
- Model loaded status
- Fruit va quality result labels
- Confidence qiymatlari oralig‘i

Test natijasi:

```text
7 passed
```

### 7.2. Frontend build

Frontend build command:

```powershell
npm run build
```

Natija:

- TypeScript compile passed
- Vite production build passed
- 35 module transform qilindi
- Build assets yaratildi

### 7.3. Dataset integrity

Mavjud [test_dataset.py](../test_dataset.py) barcha splitlar ustida ishga tushirildi.

Natijalar:

| Dataset | Images |
|---|---:|
| Train | 1260 |
| Validation | 270 |
| Test | 270 |
| Jami | 1800 |

Har bir rasm uchun:

- RGB conversion tekshirildi.
- 256 × 256 size tekshirildi.
- Fruit label oralig‘i tekshirildi.
- Quality label oralig‘i tekshirildi.

Natija:

```text
ALL DATASET TESTS PASSED
```

### 7.4. Real integration test

Backend Uvicorn orqali 127.0.0.1:8010 portda ishga tushirildi.

Health endpoint real holatda:

```text
status=ok
model_loaded=true
device=cuda
cuda_available=true
```

Real dataset rasmidan:

```text
data\Bad Quality_Fruits\Apple_Bad\IMG20200728175856.jpg
```

curl orqali prediction so‘raldi.

Natija:

- HTTP success: `true`
- Filename: `IMG20200728175856.jpg`
- Fruit: `lime`
- Fruit confidence: `37.9602313041687%`
- Quality: `bad`
- Quality confidence: `81.57832026481628%`
- Device: `cuda`

Bu natija source rasmining haqiqiy model outputi bo‘lib, real checkpointdan qaytdi.
Fruit predictionning past confidence’i human review kerakligini ko‘rsatadi.

### 7.5. Frontend reachability

Vite dev server:

- Port: `5173`
- Address: `http://127.0.0.1:5173`
- HTTP response: `200 OK`

## 8. Environment variables

### 8.1. Backend

Backend `.env.example` fayli:

```text
HOST=127.0.0.1
PORT=8010
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

Backend hozir host va portni standalone config-dan emas, direct Uvicorn commanddan oladi.
CORS originlar config modulida environment’dan o‘qiladi.

### 8.2. Frontend

Frontend `.env.example` fayli:

```text
VITE_API_BASE_URL=http://127.0.0.1:8010
```

Frontend API base URL hardcoded joylarda takrorlanmadi; `predictionService.ts`
ichidagi yagona service konfiguratsiyasidan foydalanadi.

## 9. Run instructions

### 9.1. Backend

Project rootdan virtual environment yaratish:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Backendni ishga tushirish:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\backend"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

### 9.2. Frontend

Frontend dependencies:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm install
Copy-Item .env.example .env
npm run dev
```

### 9.3. URLs

- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:8010`
- Swagger UI: `http://127.0.0.1:8010/docs`
- Health: `http://127.0.0.1:8010/health`
- API root: `http://127.0.0.1:8010/`

## 10. Test commands

Backend:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\backend"
python -m pytest -q
```

Frontend:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI\frontend"
npm run build
npm run dev
```

Dataset:

```powershell
Set-Location "D:\Programming field\Ai\real projects\AgroGrade AI"
python test_dataset.py
```

Real API curl:

```powershell
curl.exe -F "file=@D:\Programming field\Ai\real projects\AgroGrade AI\data\Bad Quality_Fruits\Apple_Bad\IMG20200728175856.jpg" http://127.0.0.1:8010/api/v1/predict
```

## 11. Acceptance criteria status

| Criterion | Status |
|---|---|
| FastAPI backend starts | Passed |
| Existing checkpoint loads | Passed |
| GPU uses CUDA when available | Passed |
| CPU fallback implemented | Passed |
| Swagger documentation available | Passed |
| Image upload works | Passed |
| Fruit and quality predictions return | Passed |
| React frontend builds | Passed |
| Frontend sends real multipart request | Implemented |
| Prediction cards display results | Implemented |
| Error handling works | Passed |
| Backend tests pass | Passed |
| Dataset integrity tests pass | Passed |
| README setup documentation exists | Passed |

## 12. GPU information

Real environment:

- CUDA available: yes
- Selected device: `cuda`
- Health endpoint verifies CUDA availability
- CPU fallback implemented through `torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- Agar GPU mavjud bo‘lmasa, model avtomatik CPU’da ishlaydi

## 13. Known limitations

Hozircha MVP scope ichida quyidagilar qo‘shilmagan:

- Object detection
- Bounding boxes
- Multiple fruit detection
- Image database storage
- Uploaded image retention
- Authentication
- PostgreSQL/Redis
- Docker
- Admin dashboard

Modelning mavjud evaluation natijalariga asosan:

- Fruit test accuracy: `67.04%`
- Quality test accuracy: `89.26%`

Bu qiymatlar documentation yoki UI’da aniqlikni yuqori ko‘rsatish uchun o‘zgartirilmagan.
Softmax confidence qiymati calibrated ishonchlilik emas; real model probability sifatida
ko‘rsatiladi.

## 14. Final status

Loyiha hozir:

- Real pretrained checkpoint bilan ishlaydi.
- GPU va CPU fallback’ni qo‘llab-quvvatlaydi.
- Rasm validation va preprocessing bilan bog‘langan.
- Two-head model inference orqali ikkita natija qaytaradi.
- Professional responsive React UI bilan to‘liq frontendga ega.
- Backend va frontend integration uchun tayyor.
- Backend testlari, frontend build va dataset integrity testlari bilan tekshirilgan.

## 15. Follow-up audit and verification

2026-12-15 kuni dastlabki MVP ustida qo‘shimcha source audit, hardening va browser
integration verification bajarildi. Batafsil audit va final test dalillari:

- [FINAL_AUDIT.md](FINAL_AUDIT.md)
- [REMAINING_TASKS_COMPLETED.md](REMAINING_TASKS_COMPLETED.md)

Keyingi o‘zgarishlar:

- `/api/v1/predict` uploadni 64 KiB chunklarda o‘qiydi va 10 MiB dan oshganda 413 qaytaradi.
- Pillow decompression-bomb va dimension himoyalari saqlandi; preprocessingdagi PIL image
  resurslari yopiladi.
- CPU-bound preprocessing va model inference async event loopni band qilmaslik uchun
  threadpool’da bajariladi.
- Backend logga exception detailni chiqaradi, clientga esa ichki tracebackni uzatmaydi.
- `FRUIT_REVIEW_THRESHOLD` va `QUALITY_REVIEW_THRESHOLD` `.env` yoki environment’dan
  o‘qiladi, qiymatlar 0–1 oralig‘ida finite bo‘lishi tekshiriladi.
- API response review flag va sabablarini qaytaradi; UI tegishli prediction(lar) uchun
  “Manual review recommended” ko‘rsatadi.
- Frontend automated test framework va testlar qo‘shildi.
- Real browser’da upload → FastAPI → checkpoint → natija kartalari end-to-end tekshirildi.
- Validation asosidagi temperature scaling tajribasi va reliability diagramlar yaratildi.

Final tekshiruv:

- Backend: 13 passed.
- Frontend: 21 passed.
- Frontend production build: passed.
- Dataset integrity: 1800 images passed.
- Browser E2E: real prediction 200 OK; empty/corrupt uploadlar 400; unsupported va
  oversized uploadlar user-friendly xabar bilan rad etildi.
- GPU real browser integration: CUDA.
- CPU fallback: backend testida checkpoint yuklandi va prediction bajarildi.

Temperature scaling validation split’da barcha calibration metrikalarini ikki head’da
yaxshilagan, lekin test split’da ikkalasining ham NLL, Brier va ECE ko‘rsatkichlari
yomonlashgan. Shuning uchun calibration API inference’ga ulanmagan; softmax outputlar
o‘zgarishsiz qoldi. Validation/test raqamlari va diagrammalar
[calibration results](../reports/calibration/calibration_results.json) hamda
[reliability diagrams](../reports/calibration) ichida saqlangan.
