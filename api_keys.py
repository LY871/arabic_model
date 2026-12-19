"""Finds GROQ_API_KEY: from .env / the environment when running locally,
or from the app's Secrets when deployed on Streamlit Community Cloud."""
import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv

# Look for .env next to this file first, then in the folder streamlit was started from
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(find_dotenv(usecwd=True))


def get_groq_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        # Streamlit Community Cloud: Settings -> Secrets ->  GROQ_API_KEY = "gsk_..."
        import streamlit as st
        key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        key = ""
    if key:
        os.environ["GROQ_API_KEY"] = key
    return key
