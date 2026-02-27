# SkinAI

An educational skin image assessment app with a modern React frontend and a FastAPI backend. Users can upload a photo or use the device camera to capture frames and receive a structured assessment. For production-style demos, the backend supports ONNX Runtime so you can plug in a trained model; when no model is present it safely falls back to curated mock outputs.

## Highlights

- Upload or camera capture with front/back switch and optional live mode
- FastAPI `/predict` endpoint with strict image validation
- ONNX Runtime integration (top‑1) with automatic fallback to mock predictions
- Rich disease metadata: name, description, criticality, recommended action
- Tailwind CSS UI with responsive layout and accessibility-friendly controls

## Architecture

- Frontend (React + Vite + Tailwind): Presents the capture/upload UI, submits images to the backend, and renders results with clear criticality badges and guidance.
- Backend (FastAPI): Validates images with Pillow, performs ONNX inference if a model is available, maps the predicted class to disease info, and returns a structured JSON response. Falls back to mock predictions for offline development and demos.
- Optional Model: An ONNX classifier placed at `backend/models/skin_model.onnx`. The app preprocesses to NCHW (1,3,224,224) using ImageNet mean/std.

## Tech Stack

- Frontend: React 18, Vite 5, Tailwind CSS, PostCSS, Autoprefixer
- Backend: FastAPI, Uvicorn, Pillow, Pydantic
- Inference (optional): ONNX Runtime, NumPy

## Project Structure

```
Skin/
├─ backend/
│  ├─ main.py                   # FastAPI app (+ optional ONNX inference)
│  ├─ requirements.txt          # Python dependencies
│  └─ models/
│     └─ skin_model.onnx        # Optional ONNX model (not committed)
├─ frontend/
│  ├─ index.html
│  ├─ package.json
│  ├─ vite.config.js
│  ├─ tailwind.config.js
│  ├─ postcss.config.js
│  └─ src/
│     ├─ App.jsx                # UI: upload, camera, results
│     ├─ main.jsx               # React bootstrap
│     └─ index.css              # Tailwind base styles
└─ README.md
```

## Prerequisites

- Windows/macOS/Linux
- Python 3.10+
- Node.js (LTS)

## Getting Started (Local)

### Backend

1) Install dependencies:

```
cd Skin
python -m pip install -r backend\requirements.txt
```

2) Start the API:

```
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

3) Open interactive docs:

```
http://localhost:8000/docs
```

### Frontend

1) Install and run:

```
cd frontend
npm install
npm run dev
```

2) Open the app:

```
http://localhost:5173/
```

## ONNX Model (Optional)

- Put your model at:

```
backend/models/skin_model.onnx
```

- Expected input: float32 NCHW (1,3,224,224), normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- Output: logits array of length `num_classes`. The app applies softmax and selects the top index, mapping it to a disease entry.
- If the model is missing or fails, the system returns a realistic mock result from built-in disease data.

## API Reference

### POST `/predict`

- Content-Type: `multipart/form-data`
- Field: `file` (image/*)
- Responses:
  - 200: `{ disease_name, description, criticality, action_required }`
  - 400: `{"detail": "Invalid file type"}` or `{"detail": "Invalid image"}`

## Using the Camera

- Click “Camera” in the app and allow browser permission when prompted.
- Switch between front/back cameras with “Switch Camera”.
- Use “Live On” to capture frames every few seconds for continuous assessments.
- If the preview doesn’t appear, close other apps using the camera and try “Switch Camera”.

## Troubleshooting

- Camera blocked: Allow permission in the browser; try Chrome/Edge on desktop.
- Port in use: Change Uvicorn port with `--port 8001` and update fetch URL if needed.
- ONNX missing: Place `skin_model.onnx` in `backend/models` or rely on mock predictions.
- Node errors: Delete `frontend/node_modules` and `package-lock.json`, then `npm install`.

## Scripts

- Backend:
  - `python -m uvicorn backend.main:app --reload`
- Frontend:
  - `npm run dev`

## Disclaimer

This project is for educational purposes and is not a medical device. It does not provide medical advice or diagnosis. For any health questions, consult a licensed healthcare professional.

## License

Choose and add a license file (e.g., MIT) before publishing publicly.
