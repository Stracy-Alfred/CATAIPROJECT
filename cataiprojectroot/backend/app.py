from flask import Flask, request, jsonify
import numpy as np
import librosa
import pickle
import os
import random
import soundfile as sf
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Allow requests from frontend

# Load model and label encoder
with open(r"C:/Users/Danio Stracy/Desktop/Hackathon/cataiprojectroot/cataiprojectroot/backend/cat_meow_model_new.pkl", "rb") as f:
    model, label_encoder = pickle.load(f)

SAMPLE_RATE = 22050
DURATION = 6.0

# Define sentences
CAT_SENTENCES = {
    "Brushing": [
        "Purrrr... feels so good...",
        "More, please! That's the spot.",
        "Mrowww... keep going...",
    ],
    "Waiting for Food": [
        "Meeeeeowww! Is it dinner time yet?",
        "I'm hungry! Give me food!",
        "Where is my food, human?",
    ],
    "Isolation": [
        "Mrow? Where did everyone go?",
        "Meeeoww, I am all alone",
        "I am not getting enough attention!",
    ],
}
HUMAN_LABEL = "Human Speech"


def extract_features(audio, sr):
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfccs_scaled = np.mean(mfccs.T, axis=0)

    zcr = librosa.feature.zero_crossing_rate(audio)
    zcr_scaled = np.mean(zcr)

    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)
    spectral_scaled = np.mean(spectral_centroids)

    features = np.concatenate([mfccs_scaled, [zcr_scaled, spectral_scaled]])
    return features


@app.route("/")
def index():
    return jsonify({"status": "ok", "message": "Backend is running"})


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    filename = "uploaded_audio.wav"
    file.save(filename)

    try:
        audio, sr = librosa.load(filename, sr=SAMPLE_RATE, duration=DURATION)
        features = extract_features(audio, sr)
        features = np.reshape(features, (1, -1))

        prediction = model.predict(features)
        predicted_index = np.argmax(prediction)
        predicted_class = label_encoder.inverse_transform([predicted_index])[0]

        sentences_list = (
            CAT_SENTENCES.get(predicted_class, [])
            if predicted_class != HUMAN_LABEL
            else []
        )
        random_sentence = random.choice(sentences_list) if sentences_list else None

        response = {
            "predicted_class": predicted_class,
            "suggestion": random_sentence,
            "sentences": sentences_list,
            "message": "Human speech detected, please upload a cat meow"
            if predicted_class == HUMAN_LABEL
            else "Cat meow detected!",
        }

        os.remove(filename)
        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)