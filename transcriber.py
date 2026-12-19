from pathlib import Path
import tempfile
import time
import torch
import streamlit as st
import numpy as np

def transcribe_with_groq(audio_data, model_name="whisper-large-v3"):
    """Transcribe with Whisper running on Groq's servers (no local model needed)."""
    from groq import Groq
    from api_keys import get_groq_key

    progress_bar = st.progress(0, text="Sending audio to Groq Whisper...")
    try:
        start_time = time.time()
        client = Groq(api_key=get_groq_key())
        result = client.audio.transcriptions.create(
            file=("recording.wav", audio_data),
            model=model_name,
            language="ar",
            response_format="json",
            temperature=0.0,
        )
        transcription_time = time.time() - start_time
        progress_bar.empty()
        return {"text": (result.text or "").strip(), "time": transcription_time, "language": "ar"}
    except Exception as e:
        progress_bar.empty()
        st.error(f"Transcription error (Groq): {e}")
        return None


def process_transcription(model, audio_data):
    
    
    # Create a progress bar
    progress_bar = st.progress(0, text="File processing started...")
    
    try:
        progress_bar.progress(30, text="Saving audio file temporarily...")

        # 1. Save temporary audio file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_data)
            temp_path = tmp.name

        progress_bar.progress(60, text="Transcribing...")
        
        # 2. Transcription process
        start_time = time.time()
        # Use fp16 if CUDA is available for faster processing
        fp16_status = torch.cuda.is_available()
        
        # Call the transcription function with the specified language "ar"
        result = model.transcribe(temp_path, language="ar", fp16=fp16_status)
        transcription_time = time.time() - start_time

        # 3. Delete temporary file after processing
        Path(temp_path).unlink()

        progress_bar.progress(100, text="Transcription completed!")
        progress_bar.empty()
        
        # Return results
        return {
            "text": result["text"].strip(),
            "time": transcription_time,
            "language": result["language"]
        }
    
    except Exception as e:
        progress_bar.empty()
        st.error(f"Error: {e}")
        return None
