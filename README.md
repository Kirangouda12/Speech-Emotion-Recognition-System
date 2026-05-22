[SPEECH_README.md](https://github.com/user-attachments/files/28137556/SPEECH_README.md)
# 🎙️ Speech Emotion Recognition System

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![NLP](https://img.shields.io/badge/NLP-NLTK-green)
![ML](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Speech](https://img.shields.io/badge/Speech-Google%20API-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Project Overview

A real-time **Speech Emotion Recognition System** that listens to live microphone input, transcribes speech using **Google Speech Recognition API**, and classifies the emotional tone using an **NLP-based Machine Learning pipeline**.

The system combines **speech-to-text**, **text preprocessing (NLP)**, and **Naive Bayes classification** with **TF-IDF vectorization** to detect emotions from spoken words.

---

## 🏗️ System Architecture

```
Microphone Input
      │
      ▼
┌─────────────────────┐
│  Speech Recognition  │  ◄── Google Speech API (SpeechRecognition)
│  (Audio → Text)      │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   NLP Preprocessing  │  ◄── Tokenization, Lemmatization,
│                      │       Stopword Removal (NLTK)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  TF-IDF Vectorizer   │  ◄── Converts text to numerical features
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Multinomial Naive   │  ◄── Emotion classification
│  Bayes Classifier    │
└────────┬────────────┘
         │
         ▼
    Emotion Output
  (Happy / Sad / Angry
   Fear / Surprise ...)
```

---

## 📂 Repository Structure

```
├── check_aud.py              # Audio device check utility (PyAudio)
├── emotion_recognizer.py     # Main emotion recognition system
└── README.md
```

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
|----------|------------------|
| **Language** | Python 3.8+ |
| **Speech Recognition** | SpeechRecognition, PyAudio, Google Speech API |
| **NLP** | NLTK (Tokenization, Lemmatization, Stopwords) |
| **Machine Learning** | Scikit-learn (TF-IDF, Naive Bayes, Pipeline) |
| **Evaluation** | Confusion Matrix, Classification Report |
| **Visualization** | Matplotlib, Seaborn |
| **Data Handling** | Pandas, NumPy |

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Kirangouda12/Speech-Emotion-Recognition-System.git
cd Speech-Emotion-Recognition-System
```

### 2. Install Dependencies
```bash
pip install speechrecognition pyaudio nltk scikit-learn matplotlib seaborn pandas numpy
```

### 3. Download NLTK Resources
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### 4. Check Audio Devices
```bash
python check_aud.py
```

### 5. Prepare Training Data
Organize your text data in the following structure:
```
data/
├── happy/
│   ├── text1.txt
│   └── text2.txt
├── sad/
│   ├── text1.txt
│   └── text2.txt
├── angry/
│   └── text1.txt
└── fear/
    └── text1.txt
```

### 6. Run the System
```bash
python emotion_recognizer.py
```

---

## 🔄 How It Works

1. **Audio Check** — `check_aud.py` verifies available audio input devices using PyAudio
2. **Training** — The model reads labeled text files, preprocesses with NLTK, and trains a TF-IDF + Naive Bayes pipeline
3. **Live Recognition** — Microphone captures speech → Google API transcribes → NLP preprocesses → model predicts emotion
4. **Evaluation** — Outputs confusion matrix heatmap and precision/recall/F1 bar chart

---

## 📊 Model Evaluation

The system generates two visualizations after training:

- **Confusion Matrix** — Heatmap showing true vs predicted emotion labels
- **Classification Report** — Bar chart of Precision, Recall, and F1-Score per emotion class

---

## 🚀 Key Features

- 🎤 **Real-time microphone input** with ambient noise adjustment
- 🔤 **Google Speech-to-Text** transcription
- 🧹 **NLP preprocessing** — tokenization, lemmatization, stopword removal
- 🤖 **ML Pipeline** — TF-IDF vectorization + Multinomial Naive Bayes
- 📊 **Visual evaluation** — confusion matrix and classification report plots
- 🔁 **Interactive loop** — continuously recognizes emotions until user exits

---

## 👤 Author

**Kirangouda**
- GitHub: [@Kirangouda12](https://github.com/Kirangouda12)
- BE/CSE (AI & ML) Graduate | ML & NLP Enthusiast

---

## 📄 License

This project is licensed under the MIT License.
