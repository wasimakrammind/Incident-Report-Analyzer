import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(page_title="Incident Report Analyzer", layout="wide", page_icon="🚨")

st.markdown("""
    <style>
    .block-container { padding-top: 1.5rem; }
    .metric-label { font-size: 13px !important; }
    </style>
""", unsafe_allow_html=True)

st.title("🚨 Multimodal Incident Report Analyzer")
st.caption("AI for Engineers — Group Assignment Dashboard")
st.divider()

# ── load CSVs ─────────────────────────────────────────────────
OUTPUT_DIR = "outputs"

def load(fname):
    path = os.path.join(OUTPUT_DIR, fname)
    return pd.read_csv(path) if os.path.exists(path) else None

final_df = load("final_incident_report.csv")
audio_df = load("audio_output.csv")
pdf_df   = load("pdf_output.csv")
image_df = load("image_output.csv")
video_df = load("video_output.csv")
text_df  = load("text_output.csv")

if final_df is None:
    st.warning("No final report found. Run integration/integrate.py first.")
    st.stop()

# ── SIDEBAR ───────────────────────────────────────────────────
st.sidebar.header("🔍 Filters")
sev_opts = ["All"] + sorted(final_df["Final_Severity"].dropna().unique().tolist())
sel_sev  = st.sidebar.selectbox("Severity", sev_opts)
search   = st.sidebar.text_input("Search by Incident ID / Event")

st.sidebar.divider()
st.sidebar.markdown("**Data Sources**")
for label, df in [("Audio", audio_df), ("PDF", pdf_df), ("Images", image_df), ("Video", video_df), ("Text", text_df)]:
    icon = "✅" if df is not None else "❌"
    st.sidebar.markdown(f"{icon} {label}")

filtered = final_df.copy()
if sel_sev != "All":
    filtered = filtered[filtered["Final_Severity"] == sel_sev]
if search:
    mask = filtered.apply(lambda r: r.astype(str).str.contains(search, case=False).any(), axis=1)
    filtered = filtered[mask]

# ── TOP METRICS ───────────────────────────────────────────────
total      = len(final_df)
high_count = len(final_df[final_df["Final_Severity"] == "High"])
med_count  = len(final_df[final_df["Final_Severity"] == "Medium"])
low_count  = len(final_df[final_df["Final_Severity"] == "Low"])
active_mod = sum(x is not None for x in [audio_df, pdf_df, image_df, video_df, text_df])

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Incidents",   total)
c2.metric("🔴 High",           high_count,  delta="Urgent",  delta_color="inverse")
c3.metric("🟠 Medium",         med_count)
c4.metric("🟢 Low",            low_count,   delta_color="off")
c5.metric("Modalities Active", f"{active_mod} / 5")

st.divider()

# ── CHARTS ROW 1 ──────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Severity Distribution")
    sev_counts = final_df["Final_Severity"].value_counts().reset_index()
    sev_counts.columns = ["Severity", "Count"]
    color_map = {"High": "#e63946", "Medium": "#f4a261", "Low": "#2a9d8f"}
    fig = px.pie(sev_counts, values="Count", names="Severity",
                 color="Severity", color_discrete_map=color_map,
                 hole=0.45)
    fig.update_traces(textposition="outside", textinfo="percent+label")
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False, height=280)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Crime Topics (Text)")
    if text_df is not None and "Topic" in text_df.columns:
        tc = text_df["Topic"].value_counts().reset_index()
        tc.columns = ["Topic", "Count"]
        fig2 = px.bar(tc, x="Count", y="Topic", orientation="h",
                      color="Count", color_continuous_scale="Blues")
        fig2.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=280,
                           coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Text data not available")

with col3:
    st.subheader("Audio Urgency Distribution")
    if audio_df is not None:
        fig3 = px.histogram(audio_df, x="Urgency_Score", nbins=10,
                            color_discrete_sequence=["#e76f51"])
        fig3.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=280,
                           xaxis_title="Urgency Score", yaxis_title="Count")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Audio data not available")

st.divider()

# ── CHARTS ROW 2 ──────────────────────────────────────────────
col4, col5 = st.columns(2)

with col4:
    st.subheader("Incidents by Modality Signals")
    counts = {
        "Audio Events":   len(final_df["Audio_Event"].dropna()),
        "PDF Docs":       len(final_df["PDF_Doc_Type"].dropna()),
        "Image Scenes":   len(final_df["Image_Scene"].dropna()),
        "Video Events":   len(final_df["Video_Event"].dropna()),
        "Text Reports":   len(final_df["Text_Crime_Type"].dropna()),
    }
    fig4 = px.bar(x=list(counts.keys()), y=list(counts.values()),
                  color=list(counts.values()), color_continuous_scale="Viridis",
                  labels={"x": "Modality", "y": "Records"})
    fig4.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=260,
                       coloraxis_showscale=False)
    st.plotly_chart(fig4, use_container_width=True)

with col5:
    st.subheader("Text Sentiment Breakdown")
    if text_df is not None and "Sentiment" in text_df.columns:
        sent = text_df["Sentiment"].value_counts().reset_index()
        sent.columns = ["Sentiment", "Count"]
        fig5 = px.pie(sent, values="Count", names="Sentiment",
                      color="Sentiment",
                      color_discrete_map={"Negative": "#e63946", "Positive": "#2a9d8f"},
                      hole=0.45)
        fig5.update_traces(textposition="outside", textinfo="percent+label")
        fig5.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False, height=260)
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("Text data not available")

st.divider()

# ── INCIDENT TABLE ────────────────────────────────────────────
st.subheader(f"📋 Incident Records  ({len(filtered)} shown)")
display_cols = [c for c in [
    "Incident_ID", "Audio_Event", "PDF_Doc_Type",
    "Image_Scene", "Video_Event", "Text_Crime_Type", "Final_Severity"
] if c in filtered.columns]

def color_severity(val):
    if val == "High":   return "background-color: #ff4d4d; color: white"
    if val == "Medium": return "background-color: #f4a261; color: white"
    if val == "Low":    return "background-color: #2a9d8f; color: white"
    return ""

styled = filtered[display_cols].style.applymap(color_severity, subset=["Final_Severity"])
st.dataframe(styled, use_container_width=True, height=320)

# download button
csv_bytes = filtered.to_csv(index=False).encode("utf-8")
st.download_button("⬇ Download filtered CSV", csv_bytes, "filtered_incidents.csv", "text/csv")

st.divider()

# ── MODALITY TABS ─────────────────────────────────────────────
st.subheader("Individual Modality Detail")
tabs = st.tabs(["🎙 Audio", "📄 PDF Docs", "🖼 Images", "📹 Video", "💬 Text / Social Media"])

with tabs[0]:
    if audio_df is not None:
        st.markdown(f"**{len(audio_df)} emergency calls processed**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Distressed Calls", len(audio_df[audio_df["Sentiment"] == "Distressed"]))
        m2.metric("Avg Urgency",      round(audio_df["Urgency_Score"].mean(), 2))
        m3.metric("Unique Locations", audio_df["Location"].nunique())

        ec = audio_df["Extracted_Event"].value_counts().reset_index()
        ec.columns = ["Event", "Count"]
        fig = px.bar(ec, x="Event", y="Count", color="Count",
                     color_continuous_scale="Reds", title="Event Types")
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-30, height=300)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(audio_df, use_container_width=True)
    else:
        st.info("audio_output.csv not found. Run audio/audio_analyst.py")

with tabs[1]:
    if pdf_df is not None:
        st.markdown(f"**{len(pdf_df)} PDF documents processed**")
        m1, m2 = st.columns(2)
        m1.metric("Departments", pdf_df["Department"].nunique())
        m2.metric("Doc Types",   pdf_df["Doc_Type"].nunique())

        dt = pdf_df["Doc_Type"].value_counts().reset_index()
        dt.columns = ["Type", "Count"]
        fig = px.pie(dt, values="Count", names="Type", hole=0.4, title="Document Types")
        fig.update_layout(height=280)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pdf_df, use_container_width=True)
    else:
        st.info("pdf_output.csv not found. Run pdf/pdf_analyst.py")

with tabs[2]:
    if image_df is not None:
        st.markdown(f"**{len(image_df)} images analysed**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Fire Scenes",   len(image_df[image_df["Scene_Type"] == "Fire Scene"]))
        m2.metric("Avg Confidence", round(image_df["Confidence_Score"].mean(), 2))
        m3.metric("Scene Types",   image_df["Scene_Type"].nunique())

        sc = image_df["Scene_Type"].value_counts().reset_index()
        sc.columns = ["Scene", "Count"]
        fig = px.bar(sc, x="Scene", y="Count", color="Count",
                     color_continuous_scale="Oranges", title="Scene Types")
        fig.update_layout(coloraxis_showscale=False, height=280)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(image_df, use_container_width=True)
    else:
        st.info("image_output.csv not found. Run images/image_analyst.py")

with tabs[3]:
    if video_df is not None:
        clips = video_df["Clip_ID"].nunique()
        st.markdown(f"**{len(video_df)} frames across {clips} clips**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Persons",  int(video_df["Persons_Count"].sum()))
        m2.metric("Avg Confidence", round(video_df["Confidence"].mean(), 2))
        m3.metric("Clips",          clips)

        ev = video_df["Event_Detected"].value_counts().reset_index()
        ev.columns = ["Event", "Count"]
        fig = px.bar(ev, x="Event", y="Count", color="Count",
                     color_continuous_scale="Purples", title="Events Detected")
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-20, height=280)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(video_df, use_container_width=True)
    else:
        st.info("video_output.csv not found. Run video/video_analyst.py")

with tabs[4]:
    if text_df is not None:
        st.markdown(f"**{len(text_df)} social media posts analysed**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Negative Sentiment", len(text_df[text_df["Sentiment"] == "Negative"]))
        m2.metric("High Severity",       len(text_df[text_df["Severity_Label"] == "High"]))
        m3.metric("Unique Topics",        text_df["Topic"].nunique())

        c1, c2, c3 = st.columns(3)
        with c1:
            sent = text_df["Sentiment"].value_counts().reset_index()
            sent.columns = ["Sentiment", "Count"]
            fig = px.pie(sent, values="Count", names="Sentiment",
                         color="Sentiment",
                         color_discrete_map={"Negative": "#e63946", "Positive": "#2a9d8f"},
                         hole=0.45, title="Sentiment")
            fig.update_layout(showlegend=False, height=250, margin=dict(t=30,b=0,l=0,r=0))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            topic = text_df["Topic"].value_counts().reset_index()
            topic.columns = ["Topic", "Count"]
            fig2 = px.bar(topic, x="Count", y="Topic", orientation="h",
                          color="Count", color_continuous_scale="Blues", title="Topics")
            fig2.update_layout(coloraxis_showscale=False, yaxis_title="", height=250,
                               margin=dict(t=30,b=0,l=0,r=0))
            st.plotly_chart(fig2, use_container_width=True)
        with c3:
            sev = text_df["Severity_Label"].value_counts().reset_index()
            sev.columns = ["Severity", "Count"]
            color_map = {"High": "#e63946", "Medium": "#f4a261", "Low": "#2a9d8f"}
            fig3 = px.pie(sev, values="Count", names="Severity",
                          color="Severity", color_discrete_map=color_map,
                          hole=0.45, title="Severity")
            fig3.update_layout(showlegend=False, height=250, margin=dict(t=30,b=0,l=0,r=0))
            st.plotly_chart(fig3, use_container_width=True)

        st.dataframe(text_df, use_container_width=True)
    else:
        st.info("text_output.csv not found. Run text/text_analyst.py")

st.divider()
st.caption("Multimodal Incident Report Analyzer — AI for Engineers Group Assignment")
