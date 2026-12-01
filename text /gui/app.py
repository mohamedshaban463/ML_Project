from pathlib import Path
import sys
import streamlit as st

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from text_tab import render_text_tab

st.set_page_config(page_title="IMDB Sentiment Classifier", layout="centered")
st.title("IMDB Movie Review Sentiment")
st.caption("Part C — Text Classification")

render_text_tab()
