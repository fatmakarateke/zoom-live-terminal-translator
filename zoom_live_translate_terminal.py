import sounddevice as sd
import numpy as np
import whisper
from deep_translator import GoogleTranslator

# ---------------- Ayarlar ----------------
DURATION = 5                  # her kaç saniyede bir çeviri
SAMPLE_RATE = 16000           # örnekleme hızı

# ---------------- Modeller ----------------
model = whisper.load_model("base")
translator = GoogleTranslator(source='en', target='tr')

print("🎤 Zoom canlı çeviri başlatıldı... Ctrl+C ile durdurun.")

# ---------------- Mikrofon callback ----------------
def callback(indata, frames, time, status):
    if status:
        print(status)
    audio = indata[:, 0].astype(np.float32)
    result = model.transcribe(audio, fp16=False, language='en')
    text = result["text"].strip()
    if text:
        translated = translator.translate(text)
        print(f"🔹 {translated}")

# ---------------- Canlı akışı başlat ----------------
with sd.InputStream(
    channels=1,
    samplerate=SAMPLE_RATE,
    blocksize=int(DURATION*SAMPLE_RATE),
    device=None,  # None = varsayılan mikrofonu kullan
    callback=callback
):
    import time
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🔴 Canlı çeviri durduruldu.")
