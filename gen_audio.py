"""Озвучка фраз нейросетью Silero (голос aidar). Запускается в GitHub Actions."""
import re, json, hashlib, os, wave
from array import array
import torch

VOICE = os.environ.get("VOICE", "aidar")   # aidar, eugene, baya, kseniya, xenia
SR = 24000
PRON = {"джеб": "джэб", "хай": "хай", "лоу": "лоу"}

html = open("index.html", encoding="utf-8").read()
phrases = set()
for s in re.findall(r'"([^"\n]{2,80})"', html):
    if re.fullmatch(r"[А-Яа-яЁё\- ,]+", s):
        for p in s.split(","):
            p = p.strip().lower()
            if 2 <= len(p) <= 40:
                phrases.add(p)
phrases |= {"приготовься", "начали", "отдых", "тренировка окончена"}
phrases |= {f"раунд {i}" for i in range(1, 21)}
print("phrases:", len(phrases))

if not os.path.exists("model.pt"):
    torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v5_ru.pt", "model.pt")
model = torch.package.PackageImporter("model.pt").load_pickle("tts_models", "model")
model.to(torch.device("cpu"))

os.makedirs("www/audio", exist_ok=True)
manifest = {}
for p in sorted(phrases):
    say = " ".join(PRON.get(w, w) for w in p.replace("-", " ").split())
    audio = model.apply_tts(text=say, speaker=VOICE, sample_rate=SR)
    pcm = audio.clamp(-1, 1).mul(32767).short().tolist()
    idx = [i for i, v in enumerate(pcm) if abs(v) > 400]
    if idx:
        pad = int(SR * 0.03)
        pcm = pcm[max(0, idx[0] - pad): idx[-1] + pad]
    name = hashlib.md5(p.encode()).hexdigest()[:10] + ".wav"
    with wave.open("www/audio/" + name, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(array("h", pcm).tobytes())
    manifest[p] = name
json.dump(manifest, open("www/audio/manifest.json", "w", encoding="utf-8"), ensure_ascii=False)
print("done")
