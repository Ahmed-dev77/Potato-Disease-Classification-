from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf

# --- Initialize FastAPI ---
app = FastAPI()

# Allow CORS (if frontend is React or another client)
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "*",  # allow all for testing
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load the model directly (no Docker) ---
MODEL_PATH = r"C:\Users\PC\Desktop\Potato classification project\Saved_Models\1"
MODEL = tf.saved_model.load(MODEL_PATH)
infer = MODEL.signatures["serving_default"]

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# --- Test route ---
@app.get("/ping")
async def ping():
    return {"message": "Model API is running!"}

# --- Helper to convert uploaded file into image array ---
def read_file_as_image(data) -> np.ndarray:
    image = np.array(Image.open(BytesIO(data)).resize((256, 256)))  # adjust size if needed
    return image

# --- Prediction route ---
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, 0)
    img_batch = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    # Get predictions
    predictions = infer(img_batch)
    predictions = list(predictions.values())[0].numpy()

    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = float(np.max(predictions[0]))

    return {
        "class": predicted_class,
        "confidence": confidence
    }

# --- Run server locally ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
