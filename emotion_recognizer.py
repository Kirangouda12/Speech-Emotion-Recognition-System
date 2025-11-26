import os
import numpy as np
import speech_recognition as sr
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class NLPSpeechEmotionRecognizer:
    def __init__(self):
        # Download necessary NLTK resources
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        
        # Initialize tools
        self.recognizer = sr.Recognizer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Machine learning components
        self.model = None

    def preprocess_text(self, text):
        """
        Preprocess text for NLP analysis
        """
        tokens = word_tokenize(text.lower())
        cleaned_tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token.isalnum() and token not in self.stop_words
        ]
        return ' '.join(cleaned_tokens)

    def record_speech(self, duration=5):
        """
        Record speech from microphone
        """
        with sr.Microphone() as source:
            print("Listening... Please speak.")
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = self.recognizer.listen(source, timeout=duration)
        
        try:
            text = self.recognizer.recognize_google(audio)
            return text
        except sr.UnknownValueError:
            print("Could not understand audio")
            return None
        except sr.RequestError:
            print("Speech recognition service error")
            return None

    def prepare_training_data(self, data_path):
        """
        Prepare training data from text files
        """
        texts = []
        labels = []
        for emotion in os.listdir(data_path):
            emotion_path = os.path.join(data_path, emotion)
            if os.path.isdir(emotion_path):
                for text_file in os.listdir(emotion_path):
                    file_path = os.path.join(emotion_path, text_file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    processed_text = self.preprocess_text(text)
                    texts.append(processed_text)
                    labels.append(emotion)
        return texts, labels

    def train_model(self, data_path):
        """
        Train NLP-based emotion recognition model
        """
        texts, labels = self.prepare_training_data(data_path)
        X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42)

        self.model = Pipeline([
            ('tfidf', TfidfVectorizer()),
            ('classifier', MultinomialNB())
        ])

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        print("\nModel Performance:")
        print(classification_report(y_test, y_pred))

        self.plot_confusion_matrix(y_test, y_pred)
        self.plot_classification_report(y_test, y_pred)

    def plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot confusion matrix for model evaluation
        """
        cm = confusion_matrix(y_true, y_pred, labels=np.unique(y_true))
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=np.unique(y_true), yticklabels=np.unique(y_true))
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.show()

    def plot_classification_report(self, y_true, y_pred):
        """
        Plot precision, recall, f1-score as bar chart
        """
        report_dict = classification_report(y_true, y_pred, output_dict=True)
        df = pd.DataFrame(report_dict).transpose().iloc[:-3, :]
        df[['precision', 'recall', 'f1-score']].plot(kind='bar', figsize=(10, 6), colormap='viridis')
        plt.title('Classification Report Metrics')
        plt.ylabel('Score')
        plt.ylim(0, 1)
        plt.xticks(rotation=45)
        plt.show()

    def predict_emotion(self, text):
        """
        Predict emotion for given text
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        processed_text = self.preprocess_text(text)
        emotion = self.model.predict([processed_text])[0]
        return emotion

    def interactive_emotion_recognition(self):
        """
        Interactive emotion recognition system
        """
        while True:
            try:
                speech_text = self.record_speech()
                if speech_text:
                    processed_text = self.preprocess_text(speech_text)
                    emotion = self.predict_emotion(processed_text)
                    print(f"Transcribed Text: {speech_text}")
                    print(f"Detected Emotion: {emotion}")
                
                continue_choice = input("\nContinue? (y/n): ").lower()
                if continue_choice != 'y':
                    break
            except Exception as e:
                print(f"An error occurred: {e}")
                break


# ---- Main Function ---- #
def main():
    TRAINING_DATA_PATH = "D:\\speech-emotion-recognition\\speech-emotion-recognition\\data"
    emotion_recognizer = NLPSpeechEmotionRecognizer()
    print("Training NLP-based Emotion Recognition Model...")
    emotion_recognizer.train_model(TRAINING_DATA_PATH)
    print("\nStarting Interactive Emotion Recognition...")
    emotion_recognizer.interactive_emotion_recognition()


if __name__ == "__main__":
    main()
