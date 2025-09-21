import numpy as np
import librosa
import tensorflow as tf
import pickle
from IPython.display import Audio, display
import os
import soundfile as sf

# Define categories for the meow sounds
CAT_CATEGORIES = {
    'B': 'Brushing',
    'F': 'Waiting for Food',
    'I': 'Isolation'
}

# Define audio parameters
SAMPLE_RATE = 22050
DURATION = 6.0 # Increased to 6 seconds to match training dataset

# Define special label
HUMAN_LABEL = "Human Speech"

# Example sentences
CAT_SENTENCES = {
    'Brushing': [
        "Purrrr... feels so good...",
        "More, please! That's the spot.",
        "Mrowww... keep going...",
    ],
    'Waiting for Food': [
        "Meeeeeowww! Is it dinner time yet?",
        "I'm hungry! Give me food!",
        "Where is my food, human?"
    ],
    'Isolation': [
        "Mrow? Where did everyone go?",
        "Meeeoww, I am all alone",
        "I am not getting enough attention!"
    ]
}

def load_audio_file(file_path, sample_rate):
    """Load and preprocess audio file"""
    try:
        audio, sr = librosa.load(file_path, sr=sample_rate, duration=DURATION)
        print(f"Loaded audio file: {file_path.split('/')[-1]}")
        return audio, sr
    except Exception as e:
        print(f"Error loading {file_path}: {str(e)}")
        return None, None

def extract_features(audio, sr):
    """Extract audio features"""
    try:
        # MFCC
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        mfccs_scaled = np.mean(mfccs.T, axis=0)

        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        zcr_scaled = np.mean(zcr)

        # Spectral Centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)
        spectral_scaled = np.mean(spectral_centroids)

        features = np.concatenate([mfccs_scaled, [zcr_scaled, spectral_scaled]])
        return features
    except Exception as e:
        print(f"Error extracting features: {str(e)}")
        return None

def make_prediction(audio_file_path, model, label_encoder):
    """Loads an audio file, preprocesses it, plays it, and makes a prediction"""

    if audio_file_path.lower().endswith('.mp3'):
        try:
            print(f"Converting MP3 to WAV: {audio_file_path}")
            audio, sr = librosa.load(audio_file_path, sr=SAMPLE_RATE, duration=DURATION)
            temp_wav_path = "temp_audio.wav"
            sf.write(temp_wav_path, audio, sr, format='wav')
            print(f"Conversion to wav complete: {temp_wav_path}")
            audio, sr = load_audio_file(temp_wav_path, SAMPLE_RATE)
        except Exception as e:
            print(f"Error during MP3 to WAV conversion: {e}")
            return
    else:
        audio, sr = load_audio_file(audio_file_path, SAMPLE_RATE)

    if audio is not None:
        print("Playing Audio File")
        display(Audio(data=audio, rate=sr))

        features = extract_features(audio, sr)

        if features is not None:
            features = np.reshape(features, (1, -1))
            prediction = model.predict(features)
            probabilities = prediction[0]
            predicted_class_index = np.argmax(probabilities)
            predicted_class = label_encoder.inverse_transform([predicted_class_index])[0]

            print("Prediction Probabilities:")
            if predicted_class == HUMAN_LABEL:
                # Only show probability for human speech
                human_index = np.where(label_encoder.classes_ == HUMAN_LABEL)[0][0]
                print(f"  {HUMAN_LABEL}: {probabilities[human_index]:.4f}")
            else:
                # Only show probabilities for cat categories
                for i, label in enumerate(label_encoder.classes_):
                    if label != HUMAN_LABEL:
                        print(f"  {label}: {probabilities[i]:.4f}")
            print(f"\nPredicted Class: {predicted_class}")

            if predicted_class == HUMAN_LABEL:
                 print("\n This is an audio file of human speech. Please input an audio file of a cat meow")
            else:
                likely_sentences = CAT_SENTENCES.get(predicted_class, ["(No matching sentence found)"])
                print("\nCat might likely say: ")
                for sentence in likely_sentences:
                     print(f"- {sentence}")
        else:
            print(f"Unable to generate features for: {audio_file_path}")
    else:
        print(f"Unable to load audio from: {audio_file_path}")

    # If we had to convert to mp3 we remove the file
    if audio_file_path.lower().endswith('.mp3'):
      try:
           os.remove(temp_wav_path)
           print(f"Removed temporary wav file: {temp_wav_path}")
      except:
        print(f"Could not remove temporary wav file: {temp_wav_path}")
    # If we had to convert to mp3 we remove the file
    if audio_file_path.lower().endswith('.mp3'):
      try:
           os.remove(temp_wav_path)
           print(f"Removed temporary wav file: {temp_wav_path}")
      except:
        print(f"Could not remove temporary wav file: {temp_wav_path}")

    # If we had to convert to mp3 we remove the file
    if audio_file_path.lower().endswith('.mp3'):
      try:
           os.remove(temp_wav_path)
           print(f"Removed temporary wav file: {temp_wav_path}")
      except:
        print(f"Could not remove temporary wav file: {temp_wav_path}")


def main():
    """Main function"""
    # Load the model and the label encoder
    try:
      with open('cat_meow_model_new.pkl', 'rb') as f:
        model, label_encoder = pickle.load(f)
    except FileNotFoundError:
      print("Model file 'cat_meow_model_new.pkl' not found.")
      return

    # Get input from the user
    audio_file_path = input("Please enter the full path to the audio file you would like to analyze: ")

    # Make prediction
    make_prediction(audio_file_path, model, label_encoder)

if __name__ == "_main_":
    main()