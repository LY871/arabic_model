#Arabic Grammar Speech: An Interactive Self Learning Journey Powered with AI for Non Native Speakers

## Overview
This project implements an interactive web application designed to assist non-native speakers in learning Arabic.  
It combines Automatic Speech Recognition (ASR) for real-time transcription with a Large Language Model (LLM) for detailed grammatical correction and error analysis, including clear explanations tailored for learners.

---

## Core Objectives
- Speech Recognition (ASR): Efficiently convert learners' spoken Arabic into text using the Whisper medium model.  
- Text Correction (GEC): Correct grammatical and morphological errors in the transcribed text using an LLM.  
- Error Detection (GED): Identify specific error types via an API and provide detailed classifications to guide explanations.  
- Intelligent Feedback: Generate simplified explanations to help beginner learners understand and correct their mistakes.

---

## Run the Application Locally

### 1. Prerequisites
Ensure the following are installed on your system:

- Python 3.8+  
- FFmpeg (required for audio processing)

---

### 2. Installation
1. Clone the repository  
bash
git clone (https://github.com/Shahd698/Arabic-Grammar-Speech-An-Interactive-Self-Learning-Journey-Powered-with-AI--for-Non-Native-Speakers)]

Install dependencies

pip install -r requirements.txt
The requirements.txt file contains all necessary Python libraries for running the application.

3. Running the App
Start the application using Streamlit:

bash
streamlit run app.py

A `.env` file with `GROQ_API_KEY=...` must sit next to `app.py`. The first run downloads the Whisper medium (~1.5 GB) and AraBART GEC (~0.5 GB) models.
After running, open your browser at:
http://localhost:8501

## Deploy online for free (Streamlit Community Cloud)
Speech-to-text runs on Groq (Whisper large-v3, `ASR_BACKEND = "groq"` in config.py), so the app fits Community Cloud's memory limit.

1. Create a GitHub repository and upload every project file **plus the `images/` folder and the `.streamlit/` folder** (it holds `config.toml`; Windows/macOS may hide it, so check it appears in the repo, or create it there with *Add file → Create new file* named `.streamlit/config.toml`). Do **not** upload `.env` or `data/`.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, pick the repo, branch `main`, main file `app.py`.
3. Open **Advanced settings**: choose Python **3.12**, and in **Secrets** paste: `GROQ_API_KEY = "gsk_your_key"`
4. Click **Deploy**. The first build takes several minutes (it installs PyTorch). Share the `https://<name>.streamlit.app` link.

Notes: the SQLite database (`data/app.db`) lives inside the cloud container and can be wiped when the app restarts, sleeps or is redeployed, so accounts and history are not permanent. Every recording uses your Groq API key and quota.

Project Structure
| File/Folder                | Purpose                                                                                                         |
| :------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| app.py                 | Main Streamlit interface; handles layout, user interactions, and coordinates the workflow between all services. |
| whisper_model_loader.py | Model loading and caching service; efficiently loads the Whisper ASR model.                                    |
| gec_model_loader.py    | Loads the AraBART GEC model (CAMeL-Lab/arabart-qalb15-gec-ged-13).                                              |
| llm_analyzer.py / llm_output.py | Groq LLM analysis chain and its output schema.                                                         |
| db_functions.py        | SQLite users and recordings storage (data/app.db).                                                              |
| config.py              | Model names and LLM settings.                                                                                   |
| transcriber.py         | Core ASR logic; handles speech-to-text functionality.                                                           |
| convert_to_wav.py      | Utility to convert audio files to WAV format for processing.                                                   |
| batch_transcription.py | Utility for transcribing multiple audio files in batch mode.                                                   |
| requirements.txt       | Lists all Python dependencies required for the project.                                                         |
