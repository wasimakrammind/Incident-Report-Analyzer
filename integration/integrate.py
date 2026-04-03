import pandas as pd
import os
import numpy as np

# paths to each modality's output
AUDIO_CSV = "outputs/audio_output.csv"
PDF_CSV = "outputs/pdf_output.csv"
IMAGE_CSV = "outputs/image_output.csv"
VIDEO_CSV = "outputs/video_output.csv"
TEXT_CSV = "outputs/text_output.csv"

FINAL_OUTPUT = "outputs/final_incident_report.csv"


def load_csv_safe(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    else:
        print(f"warning: {path} not found, skipping")
        return None


def assign_incident_ids(df, prefix, id_col):
    # give each row a unique incident id based on row index
    df = df.copy()
    df["Incident_ID"] = [f"INC_{str(i+1).zfill(3)}" for i in range(len(df))]
    return df


def severity_from_signals(row):
    # combine all available signals to decide severity
    score = 0

    # audio urgency
    if not pd.isna(row.get("Audio_Urgency_Score", np.nan)):
        score += float(row["Audio_Urgency_Score"]) * 2

    # image confidence
    if not pd.isna(row.get("Image_Confidence", np.nan)):
        score += float(row["Image_Confidence"])

    # text severity
    sev = str(row.get("Text_Severity", "")).lower()
    if sev == "high":
        score += 2
    elif sev == "medium":
        score += 1

    # sentiment from audio
    sent = str(row.get("Audio_Sentiment", "")).lower()
    if sent == "distressed":
        score += 1

    if score >= 3.5:
        return "High"
    elif score >= 2.0:
        return "Medium"
    else:
        return "Low"


def integrate():
    audio_df = load_csv_safe(AUDIO_CSV)
    pdf_df = load_csv_safe(PDF_CSV)
    image_df = load_csv_safe(IMAGE_CSV)
    video_df = load_csv_safe(VIDEO_CSV)
    text_df = load_csv_safe(TEXT_CSV)

    # figure out how many incidents we have (use the largest dataset length)
    lengths = []
    for df in [audio_df, pdf_df, image_df, video_df, text_df]:
        if df is not None:
            lengths.append(len(df))

    if not lengths:
        print("no output files found. run each analyst script first.")
        return

    n_incidents = max(lengths)
    print(f"building integrated report for {n_incidents} incidents")

    # create base dataframe with incident IDs
    base_df = pd.DataFrame({"Incident_ID": [f"INC_{str(i+1).zfill(3)}" for i in range(n_incidents)]})

    # merge audio
    if audio_df is not None:
        audio_df = audio_df.reset_index(drop=True)
        audio_df["Incident_ID"] = base_df["Incident_ID"].iloc[:len(audio_df)].values
        audio_cols = {
            "Incident_ID": "Incident_ID",
            "Extracted_Event": "Audio_Event",
            "Location": "Audio_Location",
            "Sentiment": "Audio_Sentiment",
            "Urgency_Score": "Audio_Urgency_Score"
        }
        audio_small = audio_df[list(audio_cols.keys())].rename(columns=audio_cols)
        base_df = base_df.merge(audio_small, on="Incident_ID", how="left")

    # merge pdf
    if pdf_df is not None:
        pdf_df = pdf_df.reset_index(drop=True)
        pdf_df["Incident_ID"] = base_df["Incident_ID"].iloc[:len(pdf_df)].values
        pdf_cols = {
            "Incident_ID": "Incident_ID",
            "Doc_Type": "PDF_Doc_Type",
            "Date": "PDF_Date",
            "Department": "PDF_Department"
        }
        pdf_small = pdf_df[[c for c in pdf_cols.keys() if c in pdf_df.columns]].rename(columns=pdf_cols)
        base_df = base_df.merge(pdf_small, on="Incident_ID", how="left")

    # merge image
    if image_df is not None:
        image_df = image_df.reset_index(drop=True)
        image_df["Incident_ID"] = base_df["Incident_ID"].iloc[:len(image_df)].values
        img_cols = {
            "Incident_ID": "Incident_ID",
            "Scene_Type": "Image_Scene",
            "Objects_Detected": "Image_Objects",
            "Confidence_Score": "Image_Confidence"
        }
        img_small = image_df[[c for c in img_cols.keys() if c in image_df.columns]].rename(columns=img_cols)
        base_df = base_df.merge(img_small, on="Incident_ID", how="left")

    # merge video
    if video_df is not None:
        # video has multiple rows per clip, just take the most interesting event per clip
        video_summary = video_df[video_df["Event_Detected"] != "No Activity"]
        if len(video_summary) == 0:
            video_summary = video_df
        video_agg = video_summary.groupby("Clip_ID").agg({
            "Event_Detected": lambda x: x.value_counts().index[0],
            "Persons_Count": "max",
            "Confidence": "mean"
        }).reset_index()
        video_agg = video_agg.reset_index(drop=True)
        video_agg["Incident_ID"] = base_df["Incident_ID"].iloc[:len(video_agg)].values
        video_agg = video_agg.rename(columns={
            "Event_Detected": "Video_Event",
            "Persons_Count": "Video_Persons",
            "Confidence": "Video_Confidence"
        })
        base_df = base_df.merge(video_agg[["Incident_ID", "Video_Event", "Video_Persons", "Video_Confidence"]], on="Incident_ID", how="left")

    # merge text
    if text_df is not None:
        text_df = text_df.reset_index(drop=True)
        text_df["Incident_ID"] = base_df["Incident_ID"].iloc[:len(text_df)].values
        txt_cols = {
            "Incident_ID": "Incident_ID",
            "Crime_Type": "Text_Crime_Type",
            "Location_Entity": "Text_Location",
            "Sentiment": "Text_Sentiment",
            "Topic": "Text_Topic",
            "Severity_Label": "Text_Severity"
        }
        txt_small = text_df[[c for c in txt_cols.keys() if c in text_df.columns]].rename(columns=txt_cols)
        base_df = base_df.merge(txt_small, on="Incident_ID", how="left")

    # final severity score
    base_df["Final_Severity"] = base_df.apply(severity_from_signals, axis=1)

    os.makedirs("outputs", exist_ok=True)
    base_df.to_csv(FINAL_OUTPUT, index=False)
    print(f"\nfinal report saved to {FINAL_OUTPUT}")
    print(f"total incidents: {len(base_df)}")
    print(base_df.head())
    return base_df


if __name__ == "__main__":
    integrate()
