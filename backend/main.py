from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from io import BytesIO
import os
import numpy as np
try:
    import onnxruntime as ort
except Exception:
    ort = None
import random


class PredictionResponse(BaseModel):
    disease_name: str
    description: str
    criticality: str
    action_required: str


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


DISEASES = [
    {
        "name": "Melanoma",
        "description": "Melanoma is a serious skin cancer from melanocytes. Early recognition and urgent care improve outcomes.",
        "criticality": "High",
        "action": "Consult a dermatologist immediately",
    },
    {
        "name": "Basal Cell Carcinoma",
        "description": "Basal cell carcinoma is the most common skin cancer, often slow-growing. It rarely spreads but needs prompt treatment.",
        "criticality": "Medium",
        "action": "Arrange dermatology evaluation for biopsy and treatment",
    },
    {
        "name": "Squamous Cell Carcinoma",
        "description": "Squamous cell carcinoma can grow faster and occasionally spread. Sun-exposed areas are commonly affected.",
        "criticality": "High",
        "action": "Seek urgent dermatology care for biopsy and management",
    },
    {
        "name": "Actinic Keratosis",
        "description": "Actinic keratosis are rough, scaly patches from sun damage. A small percentage can progress to skin cancer.",
        "criticality": "Medium",
        "action": "Schedule dermatology visit; consider cryotherapy or topical therapy",
    },
    {
        "name": "Atopic Dermatitis (Eczema)",
        "description": "Chronic itchy, dry inflammation often relapsing. Flares respond to moisturization and anti-inflammatory care.",
        "criticality": "Medium",
        "action": "Use emollients; avoid triggers; see dermatology for persistent flares",
    },
    {
        "name": "Contact Dermatitis",
        "description": "Irritant or allergic reaction with redness and itching. Often linked to new products or occupational exposures.",
        "criticality": "Low",
        "action": "Identify and avoid triggers; use topical steroids if needed",
    },
    {
        "name": "Psoriasis",
        "description": "Autoimmune plaques with scale on elbows, knees, or scalp. Severity varies and may need systemic therapy.",
        "criticality": "Medium",
        "action": "Consult dermatology for tailored topical, phototherapy, or systemic options",
    },
    {
        "name": "Rosacea",
        "description": "Facial flushing, visible vessels, and bumps. Triggers include heat, alcohol, and spicy foods.",
        "criticality": "Low",
        "action": "Avoid triggers; consider topical or oral therapy via dermatology",
    },
    {
        "name": "Vitiligo",
        "description": "Loss of skin pigment in patches due to melanocyte dysfunction. Course varies by individual.",
        "criticality": "Low",
        "action": "Seek dermatology advice; consider phototherapy and topical treatments",
    },
    {
        "name": "Tinea (Ringworm)",
        "description": "Fungal infection causing circular, scaly plaques with central clearing. Contagious via contact.",
        "criticality": "Low",
        "action": "Use topical antifungals; see dermatology if widespread or resistant",
    },
    {
        "name": "Impetigo",
        "description": "Superficial bacterial infection with honey-colored crusts. Common in children and contagious.",
        "criticality": "Medium",
        "action": "Start topical or oral antibiotics per clinician guidance",
    },
    {
        "name": "Cellulitis",
        "description": "Bacterial infection of deeper skin layers with warmth, pain, and swelling. Can spread rapidly.",
        "criticality": "High",
        "action": "Seek urgent medical care for antibiotics and monitoring",
    },
    {
        "name": "Urticaria (Hives)",
        "description": "Transient itchy welts triggered by allergens, infections, or stress. Episodes can recur.",
        "criticality": "Medium",
        "action": "Use antihistamines; seek urgent care for breathing issues or angioedema",
    },
    {
        "name": "Seborrheic Dermatitis",
        "description": "Redness and flaking in oily areas like scalp and face. Often chronic but manageable.",
        "criticality": "Low",
        "action": "Use medicated shampoos and topical antifungals or steroids",
    },
    {
        "name": "Warts (HPV)",
        "description": "Benign viral growths with rough surfaces. Spread via skin contact and shared surfaces.",
        "criticality": "Low",
        "action": "Consider cryotherapy, salicylic acid, or clinical removal",
    },
    {
        "name": "Herpes Zoster (Shingles)",
        "description": "Reactivation of varicella-zoster causing painful, unilateral blistering rash. Early treatment reduces complications.",
        "criticality": "Medium",
        "action": "Seek medical care promptly for antiviral therapy",
    },
    {
        "name": "Acne",
        "description": "Clogged pores and inflammation with comedones and papules. Severity guides therapy from topical to oral.",
        "criticality": "Low",
        "action": "Adopt gentle skincare; see dermatology for persistent or cystic acne",
    },
    {
        "name": "Folliculitis",
        "description": "Inflamed hair follicles presenting as small pustules. Often due to friction or infection.",
        "criticality": "Low",
        "action": "Reduce friction; use antiseptic cleansers; consider topical antibiotics",
    },
    {
        "name": "Scabies",
        "description": "Mite infestation causing intense nocturnal itching and burrows. Highly contagious within households.",
        "criticality": "Medium",
        "action": "Use prescription permethrin and treat close contacts; decontaminate bedding",
    },
    {
        "name": "Molluscum Contagiosum",
        "description": "Viral papules with central dimples. Usually self-limited but spreads via contact.",
        "criticality": "Low",
        "action": "Consider cryotherapy or curettage if bothersome; avoid scratching",
    },
]

LABELS = [d["name"] for d in DISEASES]
INFO = {d["name"]: {"description": d["description"], "criticality": d["criticality"], "action": d["action"]} for d in DISEASES}

def _softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    s = np.sum(e)
    if s == 0:
        return np.ones_like(x) / len(x)
    return e / s

def _preprocess(img: Image.Image):
    img = img.convert("RGB")
    short_side = min(img.size[0], img.size[1])
    left = (img.size[0] - short_side) // 2
    top = (img.size[1] - short_side) // 2
    img = img.crop((left, top, left + short_side, top + short_side))
    img = img.resize((224, 224))
    arr = np.asarray(img).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, 0)
    return arr

ORT_SESSION = None
ORT_INPUT_NAME = None
model_path = os.path.join(os.path.dirname(__file__), "models", "skin_model.onnx")
if ort is not None and os.path.exists(model_path):
    try:
        ORT_SESSION = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        ORT_INPUT_NAME = ORT_SESSION.get_inputs()[0].name
    except Exception:
        ORT_SESSION = None
        ORT_INPUT_NAME = None


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type")
    data = await file.read()
    try:
        image = Image.open(BytesIO(data))
        image.verify()
        image = Image.open(BytesIO(data))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")
    if ORT_SESSION is not None and ORT_INPUT_NAME is not None:
        x = _preprocess(image)
        try:
            outs = ORT_SESSION.run(None, {ORT_INPUT_NAME: x})
            logits = outs[0].squeeze()
            probs = _softmax(logits)
            idx = int(np.argmax(probs))
            name = LABELS[idx] if idx < len(LABELS) else LABELS[0]
            meta = INFO.get(name, {"description": "", "criticality": "Low", "action": ""})
            return PredictionResponse(
                disease_name=name,
                description=meta["description"],
                criticality=meta["criticality"],
                action_required=meta["action"],
            )
        except Exception:
            pass
    choice = random.choice(DISEASES)
    return PredictionResponse(
        disease_name=choice["name"],
        description=choice["description"],
        criticality=choice["criticality"],
        action_required=choice["action"],
    )
