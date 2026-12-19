import streamlit as st
import whisper
import torch

# Cache the model and prevent reloading forever
@st.cache_resource(hash_funcs={torch.nn.Module: id})
def load_whisper_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load only once
    model = whisper.load_model("medium").to(device)

    return model