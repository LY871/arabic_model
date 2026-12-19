# Groq shut down llama-3.3-70b-versatile on 16 Aug 2026; openai/gpt-oss-120b is Groq's recommended replacement.
GROQ_MODEL_NAME = "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0.2
MAX_TOKENS = 5000
STOP_SEQUENCES = None

# Speech-to-text:
#   "groq"  -> Whisper large-v3 runs on Groq's servers with your GROQ_API_KEY. No local model,
#              so the app fits on free hosting (Streamlit Community Cloud).
#   "local" -> openai-whisper medium runs on this machine. Needs `pip install openai-whisper`,
#              ffmpeg, and several GB of RAM. Too big for Streamlit Community Cloud.
ASR_BACKEND = "groq"
GROQ_WHISPER_MODEL = "whisper-large-v3"

WHISPER_MODEL = "medium"
GEC_MODEL_PATH = "CAMeL-Lab/arabart-qalb15-gec-ged-13"
