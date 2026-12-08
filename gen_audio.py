"""Озвучка клипов-кирпичиков. Сначала Edge (мужской голос Дмитрий), если не вышло, то Silero."""
import re, json, hashlib, os, sys, subprocess, shutil, asyncio

EDGE_VOICE = "ru-RU-DmitryNeural"
EDGE_RATE = "+15%"
SILERO_VOICE = os.environ.get("VOICE", "aidar")
# как произносить: оригинал -> фонетика
PRON = {"джеб": "джэб", "оверхэнд": "оверхэнд", "сайд-степ": "сайд степ", "мидл": "мидл"}
EXTRA = ["двойка", "тройка", "левый хук", "правый хук", "левый апперкот", "правый апперкот",
         "оверхэнд", "по корпусу", "по печени", "лоу кик", "мидл кик", "хай кик", "колено", "локоть",
         "уклон влево", "уклон вправо", "нырок", "сайд-степ", "взрыв", "приготовься", "начали",
         "отдых", "тренировка окончена"] + [f"раунд {i}" for i in range(1, 21)]

html = open("index.html", encoding="utf-8").read()
phrases = set(EXTRA)
for s in re.findall(r'"([^"\n]{1,80})"', html):
    if re.fullmatch(r"[А-Яа-яЁё\- ,]+", s):
        for p in s.split(","):
            p = p.strip().lower()
            if 1 <= len(p) <= 40:
                phrases.add(p)
                for w in p.split():            # отдельные слова, чтобы собирать свои комбо
                    phrases.add(w)
phrases = sorted(phrases)
print("clips:", len(phrases))

def say_text(p):
    return " ".join(PRON.get(w, w) for w in p.replace("-", " ").split()) if p not in PRON else PRON[p]

def fname(p, ext):
    return hashlib.md5(p.encode()).hexdigest()[:10] + "." + ext

def run_edge():
    subprocess.run([sys.executable, "-m", "pip", "install", "-U", "edge-tts"], check=True)
    import edge_tts
    sem = asyncio.Semaphore(4)
    manifest = {}
    fails = [0]
    async def one(p):
        path = "www/audio/" + fname(p, "mp3")
        for attempt in range(3):
            try:
                async with sem:
                    await asyncio.wait_for(
                        edge_tts.Communicate(say_text(p), EDGE_VOICE, rate=EDGE_RATE).save(path), 20)
                if os.path.getsize(path) > 500:
                    manifest[p] = os.path.basename(path)
                    return
            except Exception as e:
                fails[0] += 1
                print("retry", p, repr(e), flush=True)
                if fails[0] >= 6:
                    raise RuntimeError("edge-tts не отвечает, переходим на Silero")
                await asyncio.sleep(1)
        raise RuntimeError("edge failed on " + p)
    async def main():
        await asyncio.wait_for(asyncio.gather(*(one(p) for p in phrases)), 300)
    asyncio.run(main())
    return manifest

def run_silero():
    import torch, wave
    from array import array
    SR = 24000
    if not os.path.exists("model.pt"):
        torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v5_ru.pt", "model.pt")
    model = torch.package.PackageImporter("model.pt").load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    manifest = {}
    for p in phrases:
        audio = model.apply_tts(text=say_text(p), speaker=SILERO_VOICE, sample_rate=SR)
        pcm = audio.clamp(-1, 1).mul(32767).short().tolist()
        name = fname(p, "wav")
        with wave.open("www/audio/" + name, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes(array("h", pcm).tobytes())
        manifest[p] = name
    return manifest

shutil.rmtree("www/audio", ignore_errors=True)
os.makedirs("www/audio", exist_ok=True)
try:
    manifest = run_edge()
    print("engine: edge")
except Exception as e:
    print("EDGE FAILED, fallback to Silero:", e)
    shutil.rmtree("www/audio", ignore_errors=True)
    os.makedirs("www/audio", exist_ok=True)
    manifest = run_silero()
    print("engine: silero")
json.dump(manifest, open("www/audio/manifest.json", "w", encoding="utf-8"), ensure_ascii=False)
print("done", len(manifest))
