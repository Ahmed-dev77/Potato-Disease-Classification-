import tensorflow as tf

MODEL_PATH = "C:/Users/PC/Desktop/Potato classification project/Saved_Models/1"
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

