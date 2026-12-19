import os
import whisper
import torch


MODEL = None

def get_model(model_name="medium"):

    global MODEL
    if MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Whisper model: {model_name} on {device}...")
        MODEL = whisper.load_model(model_name, device=device)
    return MODEL


class WhisperBatchTranscriber:
    def __init__(self, language="Arabic", output_folder=None):
        self.language = language
        get_model()

        self.output_folder = output_folder or "/content/drive/MyDrive/audios_transcribed"
        os.makedirs(self.output_folder, exist_ok=True)

    def transcribe_file(self, file_path):
        """Transcribe one audio file"""
        print(f" Transcribing: {file_path}")
        result = MODEL.transcribe(file_path, language=self.language)
        text = result["text"]

        base_name = os.path.basename(file_path)
        output_path = os.path.join(self.output_folder, base_name + ".txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f" Saved transcription at: {output_path}")
        return text

    def transcribe_folder(self, folder_path):
        """Transcribe all audio files in a folder"""
        supported_ext = (".mp3", ".mp4", ".m4a", ".ogg", ".wav")
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(supported_ext)]
        print(f" Found {len(files)} audio files in {folder_path}")

        for file_name in files:
            full_path = os.path.join(folder_path, file_name)
            self.transcribe_file(full_path)


if __name__ == "__main__":
    folder = "/content/drive/MyDrive/converted_wav"
    transcriber = WhisperBatchTranscriber(language="Arabic")
    transcriber.transcribe_folder(folder)

