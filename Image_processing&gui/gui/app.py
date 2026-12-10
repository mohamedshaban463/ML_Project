import sys
from pathlib import Path

import streamlit as st

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from image_tab import render

render()
