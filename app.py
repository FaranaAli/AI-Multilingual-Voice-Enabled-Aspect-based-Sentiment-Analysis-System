import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf
import numpy as np
import re
import spacy
import speech_recognition as sr

from tensorflow.keras.models import load_model
from collections import Counter
from deep_translator import GoogleTranslator
from pydub import AudioSegment
from langdetect import detect
from streamlit_mic_recorder import mic_recorder

# LOAD MODEL
model = load_model("bilstm_absa_model.h5")
nlp = spacy.load("en_core_web_sm")

# TITLE
st.title("AI-Powered Aspect-Based Sentiment Analysis System")

# USER INPUT
sentence = st.text_area("Enter a review")

language_option = st.selectbox(
    "Select Voice Language",
    [
        "English",
        "Malayalam",
        "Hindi",
        "Tamil"
    ]
)
language_codes = {
    "English": "en-IN",
    "Malayalam": "ml-IN",
    "Hindi": "hi-IN",
    "Tamil": "ta-IN"
}
st.subheader("Live Voice Review")

audio = mic_recorder(
    start_prompt="Start Recording",
    stop_prompt="Stop Recording",
    key='recorder'
)
if audio:

    with open("temp_audio.webm", "wb") as f:

        f.write(audio['bytes'])

    audio_segment = AudioSegment.from_file(
        "temp_audio.webm"
    )

    audio_segment.export(
        "converted.wav",
        format="wav"
    )

    recognizer = sr.Recognizer()

    with sr.AudioFile("converted.wav") as source:

        audio_data = recognizer.record(source)

        sentence = recognizer.recognize_google(
            audio_data,
            language=language_codes[language_option]
        )

    st.subheader("Recognized Speech")

    st.success(sentence)

if sentence:

    detected_language = detect(sentence)

    st.write("Detected Language:")

    st.success(detected_language)
    translated_sentence = GoogleTranslator(
        source='auto',
        target='en'
    ).translate(sentence)

    st.write("Translated Review:")
    st.success(translated_sentence)

    sentence = translated_sentence

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)
audio_file = st.file_uploader(
    "Upload Voice Review",
     type=["wav", "mp3", "m4a", "ogg"]
)
if audio_file is not None:

    audio = AudioSegment.from_file(audio_file)

    audio.export("converted.wav", format="wav")

    recognizer = sr.Recognizer()

    with sr.AudioFile("converted.wav") as source:

        audio_data = recognizer.record(source)

        sentence = recognizer.recognize_google(
            audio_data,
            language=language_codes[language_option]
        )

    st.subheader("Recognized Speech")

    st.success(sentence)

    # DETECT LANGUAGE

    detected_language = detect(sentence)

    st.write("Detected Language:")

    st.success(detected_language)

    # TRANSLATE TO ENGLISH

    translated_sentence = GoogleTranslator(

        source='auto',

        target='en'

    ).translate(sentence)

    st.write("Translated Review:")

    st.success(translated_sentence)

    sentence = translated_sentence

# POSITIVE WORDS
positive_words = [
    "good", "great", "excellent", "amazing", "nice", "awesome", "best", "love" , "beautiful",
    "fantastic", "wonderful", "pleasant", "delicious", "clean", "hot", "friendly", "perfect"
]

# NEGATIVE WORDS
negative_words = [
    "bad", "worst", "slow", "poor", "dirty", "disappointing", "unpleasant",
    "terrible", "awful", "hate", "rude" , "boring", "cold", "noisy", "high"
]

# NEUTRAL WORDS
neutral_words = [
    "okay", "average", "normal", "fine", "ok", "decent", "moderate"
]

# CLEAN TEXT
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# AUTOMATIC ASPECT EXTRACTION
def extract_aspects(sentence):

    doc = nlp(sentence)

    aspects = []

    for token in doc:

        if token.pos_ == "NOUN":

            aspects.append(token.text)

    return list(set(aspects))

# PREDICTION

def predict_sentiment(sentence, aspect):

    words = sentence.split()

    if aspect not in words:
        return "Aspect Not Found"

    aspect_index = words.index(aspect)

    # LOCAL CONTEXT WINDOW
    start = max(0, aspect_index - 2)
    end = min(len(words), aspect_index + 4)

    context = words[start:end]

    positive_found = False
    negative_found = False
    neutral_found = False

    for i, word in enumerate(context):

        # NEGATION HANDLING
        if word == "not" and i + 1 < len(context):

            next_word = context[i + 1]

            if next_word in positive_words:
                negative_found = True

            elif next_word in negative_words:
                positive_found = True

        elif word in positive_words:
            positive_found = True

        elif word in negative_words:
            negative_found = True

        elif word in neutral_words:
            neutral_found = True

    # FINAL DECISION
    if positive_found and not negative_found:
        return "Positive"

    elif negative_found and not positive_found and not neutral_found:
        return "Negative"

    elif neutral_found and not positive_found:
        return "Neutral"

    elif positive_found and negative_found:

        # HANDLE CONTRAST SENTENCES
        if "but" in words:
          but_index = words.index("but")

          if aspect_index < but_index:
              return "Positive"
          else:
              return "Negative"

    return "Neutral"

# BUTTON
if st.button("Analyze"):

    cleaned = clean_text(sentence)

    st.subheader("Results")

    results = []

    found = False

    aspects = extract_aspects(cleaned)

    for aspect in aspects:

        if aspect in cleaned.split():

            result = predict_sentiment(cleaned, aspect)

            results.append((aspect.capitalize(), result))

            st.write(f"{aspect.capitalize()} → {result}")

            found = True

    if not found:

        st.write("No aspects found")

    # VISUALIZATION

    if found:

        sentiments = [r[1] for r in results]

        positive_count = sentiments.count("Positive")

        negative_count = sentiments.count("Negative")

        neutral_count = sentiments.count("Neutral")

        labels = ["Positive", "Negative", "Neutral"]

        sizes = [positive_count, negative_count, neutral_count]

        fig, ax = plt.subplots()

        ax.pie(

            sizes,

            labels=labels,

            autopct='%1.1f%%'

        )

        ax.set_title("Sentiment Distribution")

        st.pyplot(fig)

    # BULK REVIEW ANALYSIS
    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.subheader("Bulk Review Analysis")

        all_results = []
        all_aspects = []
        all_sentiments = []

        for review in df["review"]:

            cleaned_review = clean_text(str(review))
            aspects = extract_aspects(cleaned_review)
            for aspect in aspects:
                sentiment = predict_sentiment(
                    cleaned_review,
                    aspect
                    )
                all_results.append({
                "Review": review,
                "Aspect": aspect,
                "Sentiment": sentiment
            })
                all_aspects.append(aspect)
                all_sentiments.append(sentiment)

        results_df = pd.DataFrame(all_results)

        st.dataframe(results_df)

        # ANALYTICS DASHBOARD

        st.subheader("Analytics Dashboard")

        # ASPECT FREQUENCY
        aspect_counts = Counter(all_aspects)

        fig1, ax1 = plt.subplots()

        ax1.bar(
            aspect_counts.keys(),
            aspect_counts.values()
        )

        ax1.set_title("Most Discussed Aspects")
        ax1.set_xlabel("Aspects")
        ax1.set_ylabel("Frequency")

        st.pyplot(fig1)

        # SENTIMENT DISTRIBUTION
        sentiment_counts = Counter(all_sentiments)

        fig2, ax2 = plt.subplots()

        ax2.bar(
            sentiment_counts.keys(),
            sentiment_counts.values()
        )

        ax2.set_title("Sentiment Distribution")
        ax2.set_xlabel("Sentiment")
        ax2.set_ylabel("Count")

        st.pyplot(fig2)

        # MOST POSITIVE / NEGATIVE
        positive_df = results_df[
            results_df["Sentiment"] == "Positive"
        ]

        negative_df = results_df[
            results_df["Sentiment"] == "Negative"
        ]

        if not positive_df.empty:

            top_positive = positive_df["Aspect"].mode()[0]

            st.success(
                f"Most Praised Aspect: {top_positive}"
            )

        if not negative_df.empty:

            top_negative = negative_df["Aspect"].mode()[0]

            st.error(
                f"Most Complained Aspect: {top_negative}"
            )
