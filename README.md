# 🎵 Raga Analyzer (BiLSTM)

This project is a phrase-based Raga Classification system using Deep Learning.

## 🎯 Features

- Upload audio and analyze raga
- Manual tonic (Sa) setting using MIDI
- Pitch extraction using CREPE
- Phrase segmentation
- BiLSTM-based raga prediction
- Supports:
  - Deshkar
  - Durga
  - Yaman

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## ▶️ Run App

```bash
streamlit run app.py
```

---

## 🧠 Model Details

* Input: Interval sequences (phrase-based)
* Feature: Interval + difference (Δ)
* Model: Bidirectional LSTM
* Output: Raga classification

---

## 📂 Structure

* `app.py` → Streamlit UI
* `model/` → trained model + metadata
* `sample_audio/` → demo audio

---

## ⚠️ Notes

* Model is trained on phrase-level sequences, not full audio
* Requires correct base MIDI (Sa) for accurate prediction
