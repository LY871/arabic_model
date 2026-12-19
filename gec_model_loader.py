import os
import torch
from transformers import AutoTokenizer, MBartForConditionalGeneration

GEC_MODEL_PATH = "CAMeL-Lab/arabart-qalb15-gec-ged-13"

# Streamlit Community Cloud gives an app at most 2 CPU cores, but torch sees the host's core
# count and would start far more threads than that, which slows generation down.
torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))


def load_gec_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(GEC_MODEL_PATH)
    model = MBartForConditionalGeneration.from_pretrained(GEC_MODEL_PATH).to(device)
    model.eval()  # inference only: no dropout, no gradient bookkeeping

    return tokenizer, model
