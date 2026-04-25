# 🎵 Raga Analyzer (BiLSTM)

This project is a **phrase-based Raga Classification system** for Hindustani Classical Music using Deep Learning.

It analyzes **interval-based musical phrases** instead of raw audio, making it **singer-independent and structurally robust**.

---

## 🎯 Features

* 🎙️ Upload audio and analyze raga
* 🎚️ Manual tonic (Sa) setting using MIDI
* 🎼 Pitch extraction using CREPE
* 🔁 Interval-based representation (relative to tonic)
* 🧠 Phrase-level sequence processing
* 🤖 BiLSTM-based raga prediction
* 🎛️ Interactive Devanagari swara input (low, mid, high octaves)
* 🧪 Direct interval testing (no audio required)

### Supported Ragas

* Deshkar
* Durga
* Yaman

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## ▶️ Run App

```bash
python app.py
```

---

## 🧠 Model Details

* **Input:** Interval sequences (phrase-based)
* **Representation:** Relative pitch (Sa = 0)
* **Feature Engineering:**

  * Interval sequence
  * Difference sequence (Δ)
* **Model:** Bidirectional LSTM (BiLSTM)
* **Output:** Raga classification (3 classes)

---

## 🏗️ System Pipeline

```text
Audio
→ Pitch Extraction (CREPE)
→ MIDI Conversion
→ Interval Calculation
→ Phrase Segmentation
→ Sequence Cleaning
→ Feature Engineering (Δ)
→ BiLSTM Prediction
→ Final Raga
```

---

## 📂 Project Structure

```text
RagaAnalyzer/
│
├── app.py
├── requirements.txt
├── README.md
│
├── model/
│   ├── final_3_raga_weights.weights.h5
│   └── final_3_raga_meta.pkl
│
└── sample_audio/   (optional)
```

---

## 🎛️ UI Capabilities

### 🎙️ Audio Mode

* Upload singing audio
* Set base MIDI (Sa)
* Automatic pitch → interval conversion
* Raga prediction with confidence

### 🎼 Swara Mode

* Click Devanagari swaras:

  * Lower octave (↓)
  * Middle octave
  * Higher octave (↑)
* Build phrase interactively
* Predict raga instantly

---

## ⚠️ Important Notes

* Model is trained on **phrase-level sequences**, not full audio
* Accuracy depends on:

  * Correct tonic (Sa)
  * Clean pitch detection
  * Valid musical phrases
* Uses **weights-based model loading** to avoid Keras version issues

---

## 🚀 Key Advantages

* ✔ Singer-independent representation
* ✔ Lightweight (no spectrogram dependency)
* ✔ Musically interpretable (swara-based)
* ✔ Real-time compatible

---

## 🔮 Future Work

* Automatic tonic detection
* Real-time microphone streaming
* Merukhand / Palta-based augmentation
* Transformer-based sequence models

---

## 👨‍💻 Author

M.Sc. Data Science & Big Data Analytics
Raga Analyzer Project
