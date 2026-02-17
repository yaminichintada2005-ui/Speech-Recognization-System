from flask import Flask, render_template, request
import os
from models.wav2vec_loader import transcribe
from pydub import AudioSegment

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"wav", "mp3"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def convert_to_wav(path):
    if path.endswith(".mp3"):
        wav_path = path.replace(".mp3", ".wav")
        audio = AudioSegment.from_file(path)
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(wav_path, format="wav")
        return wav_path
    return path

@app.route("/", methods=["GET", "POST"])
def index():
    output = ""
    warning = ""

    if request.method == "POST":
        audio = request.files.get("audio")
        language = request.form.get("language", "english")

        if audio and allowed_file(audio.filename):
            path = os.path.join(UPLOAD_FOLDER, audio.filename)
            audio.save(path)

            wav_path = convert_to_wav(path)

            try:
                output = transcribe(wav_path, language)
                if len(output.strip()) < 5:
                    warning = "⚠️ Audio may contain music or unclear speech. Accuracy may be low."
            except Exception as e:
                warning = "⚠️ Unable to transcribe this audio clearly."

    return render_template("index.html", output=output, warning=warning)

@app.route("/record", methods=["POST"])
def record():
    audio = request.files["audio"]
    language = request.form.get("language", "english")

    path = os.path.join(UPLOAD_FOLDER, "recorded.wav")
    audio.save(path)

    text = transcribe(path, language)
    return render_template("index.html", output=text)

if __name__ == "__main__":
    app.run(debug=True, port=5002)
