import pandas as pd
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from transformers import pipeline
import re
import os

# download nltk stuff
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words("english"))

# sentiment model
sentiment_pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# zero-shot classification for topic
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
TOPIC_LABELS = ["Fire", "Road Accident", "Robbery/Theft", "Assault", "Public Disturbance", "Missing Person"]


def clean_text(text):
    if not isinstance(text, str):
        return ""
    # remove urls
    text = re.sub(r"http\S+", "", text)
    # remove special chars but keep letters, numbers, spaces
    text = re.sub(r"[^a-zA-Z0-9\s.,!?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_entities(text):
    doc = nlp(text[:1000])
    entities = {
        "persons": [],
        "locations": [],
        "orgs": [],
        "dates": []
    }
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            entities["persons"].append(ent.text)
        elif ent.label_ in ["GPE", "LOC"]:
            entities["locations"].append(ent.text)
        elif ent.label_ == "ORG":
            entities["orgs"].append(ent.text)
        elif ent.label_ == "DATE":
            entities["dates"].append(ent.text)
    return entities


def get_sentiment(text):
    try:
        result = sentiment_pipe(text[:512])
        label = result[0]["label"]
        return "Negative" if label == "NEGATIVE" else "Positive"
    except:
        return "Unknown"


def get_topic(text):
    try:
        result = classifier(text[:512], TOPIC_LABELS)
        return result["labels"][0]  # top label
    except:
        return "Unknown"


def get_severity(topic, sentiment):
    # very rough rule-based severity
    high_topics = ["Fire", "Assault", "Missing Person"]
    if topic in high_topics and sentiment == "Negative":
        return "High"
    elif sentiment == "Negative":
        return "Medium"
    else:
        return "Low"


def load_jsonl(filepath):
    # the kaggle dataset is jsonl - one json object per line
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                import json
                obj = json.loads(line)
                records.append(obj)
            except:
                continue
    return records


def process_text_file(filepath, output_csv="outputs/text_output.csv"):
    print("loading dataset...")

    # figure out if it's jsonl or csv
    if filepath.endswith(".txt") or filepath.endswith(".jsonl"):
        raw_records = load_jsonl(filepath)
        # each record has a "text" field with the tweet
        texts = []
        for r in raw_records:
            tweet_text = r.get("text", "")
            # skip retweets if we want, but let's keep them
            location = ""
            if r.get("place"):
                location = r["place"].get("full_name", "")
            source = r.get("user", {}).get("screen_name", "Unknown")
            texts.append({"raw": tweet_text, "location_hint": location, "source": source})
    else:
        # try as csv
        df_raw = pd.read_csv(filepath)
        text_cols = df_raw.select_dtypes(include="object").columns.tolist()
        text_col = text_cols[0]
        print(f"using column: {text_col}")
        texts = [{"raw": str(row[text_col]), "location_hint": "", "source": "CSV"} for _, row in df_raw.iterrows()]

    results = []
    # only do first 80 to save time
    for i, item in enumerate(texts[:80]):
        raw_text = item["raw"]
        cleaned = clean_text(raw_text)

        if len(cleaned) < 15:
            continue

        text_id = f"TXT_{str(i+1).zfill(3)}"
        print(f"processing {text_id}...")

        entities = extract_entities(cleaned)
        sentiment = get_sentiment(cleaned)
        topic = get_topic(cleaned)
        severity = get_severity(topic, sentiment)

        # use location from tweet metadata if NER didnt find one
        location = ", ".join(entities["locations"]) if entities["locations"] else item["location_hint"] or "Unknown"

        results.append({
            "Text_ID": text_id,
            "Source": item["source"],
            "Raw_Text": raw_text[:200],
            "Crime_Type": topic,
            "Location_Entity": location,
            "Sentiment": sentiment,
            "Entities": str(entities),
            "Topic": topic,
            "Severity_Label": severity
        })

    result_df = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    print(f"saved {len(result_df)} records to {output_csv}")
    print(result_df.head())
    return result_df


if __name__ == "__main__":
    # supports both .txt (jsonl) and .csv
    data_file = "data/text/CrimeReport (1).txt"
    if not os.path.exists(data_file):
        # try alternate names
        for name in ["data/text/crimereport.csv", "data/text/crimereport.txt", "data/text/CrimeReport.txt"]:
            if os.path.exists(name):
                data_file = name
                break
        else:
            print("put the dataset file in data/text/ folder")
            exit()
    process_text_file(data_file)
