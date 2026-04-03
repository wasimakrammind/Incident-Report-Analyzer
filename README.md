# Multimodal Crime / Incident Report Analyzer

Group Assignment — AI for Engineers Course
Team of 5 | 100 Marks | Due: March 31, 2026

---

## Project Overview

An AI-powered system that processes unstructured data from 5 different sources — audio emergency calls, PDF police reports, crime scene images, CCTV video footage, and social media text — and merges everything into a single structured incident report with a live dashboard.

---

## Project Structure

```
/audio        - Student 1: Whisper speech-to-text + sentiment analysis
/pdf          - Student 2: PDF text extraction + NER
/images       - Student 3: YOLOv8 object detection + OCR
/video        - Student 4: Frame extraction + activity detection
/text         - Student 5: NLP on social media / crime text
/integration  - Final merge script + Streamlit dashboard
/data         - Place your datasets here (not tracked in git)
  /audio      - .wav / .mp3 audio files
  /pdfs       - .pdf police report files
  /images     - .jpg / .png scene images
  /video      - .mpg / .mp4 CCTV clips
  /text       - crimereport txt/csv file
/outputs      - All generated CSVs land here
```

---

## Step 1 — Prerequisites

Make sure you have **Python 3.10 or 3.11** installed.
Check with:
```
python --version
```

---

## Step 2 — Create Virtual Environment

```
python -m venv venv
```

---

## Step 3 — Install Dependencies

> On Windows PowerShell, do NOT use `venv\Scripts\activate` — it may be blocked.
> Instead, call python/pip directly from the venv folder like this:

```
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install PyTorch separately (CPU version is fine):
```
venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Download the spaCy language model:
```
venv\Scripts\python.exe -m spacy download en_core_web_sm
```

---

## Step 4 — Add Your Datasets

Create a `data/` folder and download the datasets into the corresponding subfolders:

| Modality | Folder | Dataset | Download Link |
|----------|--------|---------|---------------|
| Audio | `data/audio/` | 911 Calls + Wav2Vec2 | [kaggle.com/code/stpeteishii/911-calls-wav2vec2](https://www.kaggle.com/code/stpeteishii/911-calls-wav2vec2) |
| PDF | `data/pdfs/` | Arkansas PD 1033 Training Plan | [muckrock.com — Arkansas Police PDF](https://www.muckrock.com/foi/arkansas-combest-police-department-1033-training-plan-proposals/) |
| Images | `data/images/` | Roboflow Fire Detection (YOLOv8) | [universe.roboflow.com/fire-detection](https://universe.roboflow.com/search?q=fire+detection) |
| Video | `data/video/` | CAVIAR CCTV — Fight/Collapse clips | [homepages.inf.ed.ac.uk/rbf/CAVIARDATA1](http://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/) |
| Text | `data/text/` | CrimeReport Tweets | [kaggle.com/datasets/cameliasiadat/crimereport](https://www.kaggle.com/datasets/cameliasiadat/crimereport) |

> **Note:** The `data/` folder is excluded from GitHub due to large file sizes (3500+ images, 200+ audio files, video clips). However, all **pre-generated output CSVs are already included** in the `outputs/` folder, so you can review results, run the integration, and launch the dashboard without downloading any datasets.

---

## Step 5 — Run Each Component

Run each analyst script after placing the relevant dataset:

```
venv\Scripts\python.exe audio/audio_analyst.py
venv\Scripts\python.exe pdf/pdf_analyst.py
venv\Scripts\python.exe images/image_analyst.py
venv\Scripts\python.exe video/video_analyst.py
venv\Scripts\python.exe text/text_analyst.py
```

Each script reads from `data/` and writes a CSV to `outputs/`.

---

## Step 6 — Run Integration

Merges all 5 output CSVs into one final incident report:

```
venv\Scripts\python.exe integration/integrate.py
```

Output: `outputs/final_incident_report.csv`

---

## Step 8 — Launch Dashboard

```
venv\Scripts\python.exe -m streamlit run integration/dashboard.py
```

Opens automatically at `http://localhost:8501`

Dashboard includes:
- Top metrics (total incidents, severity counts, active modalities)
- Severity breakdown chart
- Topic distribution chart
- Color-coded incident table (Red = High, Orange = Medium, Green = Low)
- Individual tabs for each modality with charts and data

---

## Step 9 — Generate Report (Optional)

To generate the Word document report for the Text Analyst component:

```
venv\Scripts\python.exe generate_report.py
```

Output: `outputs/Text_Analyst_Report.docx`

---

## Outputs Summary

| File | Description |
|------|-------------|
| `outputs/audio_output.csv`         | Transcribed calls with event, location, urgency |
| `outputs/pdf_output.csv`           | Extracted PDF document info |
| `outputs/image_output.csv`         | Detected objects and scene types from images |
| `outputs/video_output.csv`         | Frame-by-frame event log from CCTV clips |
| `outputs/text_output.csv`          | NLP analysis of social media posts |
| `outputs/final_incident_report.csv`| All 5 modalities merged with severity score |
| `outputs/Text_Analyst_Report.docx` | Word report for Student 5 component |

---

## Datasets

| Student | Dataset | Download Link |
|---------|---------|---------------|
| Student 1 — Audio | 911 Calls + Wav2Vec2 | [kaggle.com/code/stpeteishii/911-calls-wav2vec2](https://www.kaggle.com/code/stpeteishii/911-calls-wav2vec2) |
| Student 2 — PDF | Arkansas PD 1033 Plan | [muckrock.com — Arkansas Police PDF](https://www.muckrock.com/foi/arkansas-combest-police-department-1033-training-plan-proposals/) |
| Student 3 — Images | Roboflow Fire Detection | [universe.roboflow.com/fire-detection](https://universe.roboflow.com/search?q=fire+detection) |
| Student 4 — Video | CAVIAR CCTV Dataset | [homepages.inf.ed.ac.uk/rbf/CAVIARDATA1](http://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/) |
| Student 5 — Text | CrimeReport Tweets | [kaggle.com/datasets/cameliasiadat/crimereport](https://www.kaggle.com/datasets/cameliasiadat/crimereport) |

---

## Tools Used

| Tool | Purpose |
|------|---------|
| openai-whisper | Audio speech-to-text transcription |
| spaCy | Named Entity Recognition |
| HuggingFace Transformers | Sentiment analysis + topic classification |
| PyMuPDF / pdfplumber | PDF text extraction |
| pytesseract | OCR for scanned documents and images |
| YOLOv8 (ultralytics) | Object detection on images and video frames |
| OpenCV | Video frame extraction |
| pandas | Data processing and CSV export |
| Streamlit | Interactive dashboard |
