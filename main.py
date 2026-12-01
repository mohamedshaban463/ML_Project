from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
PAGES = {
    "Numerical": ROOT_DIR / "numerical.py",
    "Text": ROOT_DIR / "text" / "gui" / "app.py",
    "Image": ROOT_DIR / "Image_processing&gui" / "gui" / "app.py",
}


def render_home():
    pass


st.set_page_config(page_title="ML Project", page_icon="📊", layout="wide")

pages = [st.Page(render_home, title="Home", url_path="home", default=True)]
pages.extend(
    st.Page(str(path), title=label, url_path=label.lower())
    for label, path in PAGES.items()
)
navigation = st.navigation(pages, position="hidden")

st.title("Machine Learning Project")
st.caption("Choose an application to get started.")

columns = st.columns(len(PAGES))
for column, (label, page_path) in zip(columns, PAGES.items()):
    if column.button(label, use_container_width=True):
        st.switch_page(str(page_path))

navigation.run()
