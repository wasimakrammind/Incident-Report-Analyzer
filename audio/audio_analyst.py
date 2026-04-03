import whisper
import os
import pandas as pd
import torch
from transformers import pipeline
import spacy
import re

# load spacy model - run: python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

# load whisper model (small is good enough)
model = whisper.load_model("small")

# sentiment pipeline from huggingface
sentiment_pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


def transcribe_audio(filepath):
    result = model.transcribe(filepath)
    return result["text"]


def extract_entities(text):
    doc = nlp(text)
    locations = [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC"]]
    persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    return locations, persons


def get_event_type(text):
    text_lower = text.lower()
    # simple keyword matching, not perfect but works
    if any(word in text_lower for word in ["fire", "burning", "smoke", "flames"]):
        return "Fire"
    elif any(word in text_lower for word in ["accident", "crash", "collision", "hit"]):
        return "Road Accident"
    elif any(word in text_lower for word in ["robbery", "theft", "stolen", "robbed"]):
        return "Robbery/Theft"
    elif any(word in text_lower for word in ["fight", "assault", "attack", "violence"]):
        return "Assault"
    elif any(word in text_lower for word in ["missing", "kidnap", "abduct"]):
        return "Missing Person"
    else:
        return "Unknown"


def get_urgency_score(text, sentiment_result):
    # higher urgency words bump score up
    urgency_words = ["help", "emergency", "trapped", "dying", "bleeding", "urgent", "now", "hurry", "please"]
    score = 0.5
    text_lower = text.lower()
    for word in urgency_words:
        if word in text_lower:
            score += 0.05
    # if sentiment is negative, also bump it up
    if sentiment_result[0]["label"] == "NEGATIVE":
        score += 0.1
    return round(min(score, 1.0), 2)


def process_audio_folder(audio_dir, output_csv="outputs/audio_output.csv"):
    results = []
    audio_files = [f for f in os.listdir(audio_dir) if f.endswith((".wav", ".mp3", ".m4a", ".flac"))]

    if not audio_files:
        print("no audio files found in", audio_dir)
        return

    for i, fname in enumerate(audio_files):
        fpath = os.path.join(audio_dir, fname)
        call_id = f"C{str(i+1).zfill(3)}"
        print(f"processing {fname}...")

        try:
            transcript = transcribe_audio(fpath)
            locations, persons = extract_entities(transcript)
            event = get_event_type(transcript)
            sentiment = sentiment_pipe(transcript[:512])  # truncate to avoid token limit
            urgency = get_urgency_score(transcript, sentiment)

            sentiment_label = "Distressed" if sentiment[0]["label"] == "NEGATIVE" else "Calm"

            results.append({
                "Call_ID": call_id,
                "Filename": fname,
                "Transcript": transcript[:200],  # just a excerpt
                "Extracted_Event": event,
                "Location": ", ".join(locations) if locations else "Unknown",
                "Persons": ", ".join(persons) if persons else "None",
                "Sentiment": sentiment_label,
                "Urgency_Score": urgency
            })

        except Exception as e:
            print(f"error with {fname}: {e}")
            continue

    df = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"saved to {output_csv}")
    print(df)
    return df


if __name__ == "__main__":
    process_audio_folder("data/audio")
