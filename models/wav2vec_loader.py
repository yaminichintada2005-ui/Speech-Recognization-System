import torch
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

MODELS = {
    "english": "facebook/wav2vec2-base-960h",
    "hindi": "ai4bharat/wav2vec2-large-xlsr-hindi",
    "telugu": "ai4bharat/wav2vec2-large-xlsr-telugu"
}

loaded_models = {}

def load_model(lang):
    if lang not in loaded_models:
        processor = Wav2Vec2Processor.from_pretrained(MODELS[lang])
        model = Wav2Vec2ForCTC.from_pretrained(MODELS[lang])
        loaded_models[lang] = (processor, model)
    return loaded_models[lang]

def transcribe(audio_path, lang):
    processor, model = load_model(lang)
    speech, _ = librosa.load(audio_path, sr=16000)

    inputs = processor(
        speech, return_tensors="pt", sampling_rate=16000
    ).input_values

    with torch.no_grad():
        logits = model(inputs).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.decode(predicted_ids[0])
