

import os
import subprocess

input_folder = "/content/drive/MyDrive/audios"

output_folder = "/content/drive/MyDrive/converted_wav"

os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if not filename.lower().endswith((".mp3", ".m4a", ".aac", ".ogg", ".flac", ".wma", ".webm", ".mp4")):
        continue

    input_path = os.path.join(input_folder, filename)
    output_path = os.path.join(output_folder, os.path.splitext(filename)[0] + ".wav")
    print(f"convert file: {filename} ...")
    subprocess.run(["ffmpeg", "-i", input_path, output_path])
    print(f"file saved in: {output_path}")
