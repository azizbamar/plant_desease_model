import io
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import tensorflow as tf

# === Chargement du modèle TensorFlow Lite ===
MODEL_PATH = "plant_disease_fp32.tflite"
LABELS_PATH = "labels.txt"

# Charger les étiquettes
LABELS = [l.strip() for l in open(LABELS_PATH, encoding="utf-8") if l.strip()]

# Charger le modèle TFLite
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# === Création de l'application FastAPI ===
app = FastAPI(title="Plant Disease Detection API")

# Activer CORS (pour que Flutter puisse se connecter)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Route principale ===
@app.get("/")
def root():
    return {"status": "ok", "message": "API for plant disease detection is running", "endpoints": ["/predict", "/docs"]}


# === Route de prédiction ===
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Lire l'image envoyée
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((128, 128))

    # Prétraitement
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    # Inférence
    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]["index"])[0]

    # Résultat
    idx = int(np.argmax(output_data))
    confidence = float(output_data[idx])

    return {
        "label": LABELS[idx],
        "confidence": round(confidence, 4),
    }


# === Lancer le serveur localement ===
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
