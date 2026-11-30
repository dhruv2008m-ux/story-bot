"""
kids3d_pipeline.py - English kids channel: random daily rhyme / poem / story with soft-3D
baby animals that move their hands and legs (no AI images, no image service needed).
Used by story_video_bot_v3.py for the channel 'kids_en'.
"""
import os, json, random, datetime
import numpy as np
from moviepy.editor import (VideoClip, AudioFileClip, AudioClip, CompositeAudioClip,
                            concatenate_videoclips, concatenate_audioclips)
import kids3d as k

FPS = int(os.environ.get("FPS", "12"))
W, H = 1280, 720
VW, VH = 720, 1280          # vertical short is drawn at 720x1280 and saved as 1080x1920

NARRATOR = {"rhyme": ("en-US-AnaNeural", "-8%", "+2Hz"),
            "poem": ("en-US-AriaNeural", "-14%", "+0Hz"),
            "story": ("en-US-JennyNeural", "-4%", "+0Hz")}
POOL = {"m": ["en-US-GuyNeural", "en-US-ChristopherNeural", "en-GB-RyanNeural", "en-AU-WilliamNeural", "en-IN-PrabhatNeural"],
        "f": ["en-US-MichelleNeural", "en-GB-SoniaNeural", "en-IN-NeerjaNeural", "en-AU-NatashaNeural", "en-US-AnaNeural"]}
PITCH = [22, 12, 30]        # cute baby-animal pitch, different for each character

RHYME_THEMES = ["colors", "counting 1 to 10", "fruits", "vehicles", "rain", "animal sounds", "days of the week",
                "body parts", "morning routine", "birds", "bedtime", "vegetables", "washing hands", "clapping and dancing"]
POEM_THEMES = ["the moon and stars", "a rainy day", "mother's love", "best friends", "the sun in the morning",
               "butterflies", "a little seed growing", "sleeping time", "the ocean", "falling leaves", "kindness"]
STORY_MORALS = ["sharing", "honesty", "kindness", "helping friends", "bravery", "never giving up", "listening to parents",
                "saying sorry", "patience", "teamwork", "not being greedy", "being clean"]
PLACES = ["meadow", "forest", "farm", "pond", "beach", "night garden"]

SCHEMA = f"""Return JSON: {{"title": "catchy title under 70 chars", "description": "short description", "tags": ["..."],
"animals": [{{"id": "a1", "animal": one of {k.ANIMAL_NAMES}, "name": "cute name", "voice": "m" or "f"}}],
"scenes": [{{"background": one of {k.BACKGROUNDS}, "stage": ["a1"], "actions": {{"a1": one of {k.ACTIONS}}},
"lines": [{{"who": "narrator" or an animal id, "text": "words spoken in simple English"}}]}}]}}"""


def build_prompt(kind, topic):
    if kind == "rhyme":
        return f"""Write an ORIGINAL nursery rhyme song for toddlers (do NOT copy any existing rhyme). {topic}
4 verses of 4 short rhyming lines, plus a catchy 2-line chorus after each verse. Simple words, strong rhythm.
Exactly 14 scenes, each scene = 2 lines of the lyrics, spoken by "narrator". Use 1-2 baby animals on stage.
Choose each scene's actions to MATCH the words (clap -> clap, jump -> jump, walk -> walk, sleep -> sleep, happy -> dance or laugh...).
Keep the same background within a verse. {SCHEMA}"""
    if kind == "poem":
        return f"""Write an ORIGINAL gentle poem for young children. {topic}
Exactly 8 scenes, each scene = 2 or 4 short rhyming lines spoken by "narrator", calm and warm. Use 1 baby animal on stage (sometimes 2).
Actions should be soft and match the words (idle, wave, sleep, walk, point, laugh, sad, surprised). {SCHEMA}"""
    return f"""Write an ORIGINAL moral story for kids aged 3-8, about 5 minutes when spoken. {topic}
Exactly 24 scenes. Each scene has a narrator line (max 20 words) and, in most scenes, 1-3 short dialogue lines (max 12 words each)
spoken by the animals (use their ids in "who"). 2-3 baby animals as characters, each with a different personality and name.
Put only the animals who are in the scene on "stage" (1-3). Actions must match what happens (cry, laugh, eat, walk, run, jump, wave, sad, surprised...).
Scene 1 is a fun hook. Nothing scary or violent. End with a kind moral. {SCHEMA}"""


def clean(story, kind):
    animals = {}
    for a in story.get("animals", []):
        aid = a.get("id")
        if not aid:
            continue
        animals[aid] = dict(id=aid, animal=a.get("animal") if a.get("animal") in k.ANIMAL_NAMES else "bunny",
                            name=a.get("name", "Friend"), voice="m" if a.get("voice") == "m" else "f")
    if not animals:
        animals["a1"] = dict(id="a1", animal="bunny", name="Bunny", voice="f")
    ids = list(animals)
    scenes = []
    for sc in story.get("scenes", []):
        bg = sc.get("background") if sc.get("background") in k.BACKGROUNDS else "meadow"
        stage = [i for i in sc.get("stage", []) if i in animals][:3] or ids[:1]
        acts = sc.get("actions", {}) if isinstance(sc.get("actions"), dict) else {}
        default = "dance" if kind == "rhyme" else "idle"
        acts = {i: (acts.get(i) if acts.get(i) in k.ACTIONS else default) for i in stage}
        lines = []
        for ln in sc.get("lines", []):
            if not ln.get("text"):
                continue
            who = ln.get("who", "narrator")
            lines.append(dict(who=who if (who == "narrator" or who in animals) else "narrator", text=ln["text"]))
        if lines:
            scenes.append(dict(background=bg, stage=stage, actions=acts, lines=lines))
    if len(scenes) < 5:
        raise RuntimeError("Story too short, run again")
    return animals, scenes


def assign_voices(animals, kind):
    nv = NARRATOR[kind]
    vm = {"narrator": dict(voice=nv[0], rate=nv[1], pitch=nv[2], fallback="en-US-JennyNeural")}
    used = {"m": 0, "f": 0}
    for i, (aid, a) in enumerate(animals.items()):
        g = a["voice"]
        pool = [v for v in POOL[g] if v != nv[0]]
        n = used[g]; used[g] += 1
        vm[aid] = dict(voice=pool[n % len(pool)], rate="+0%", pitch=f"{PITCH[i % 3]:+d}Hz", fallback="en-US-JennyNeural")
    return vm


def make_scene_clip(sc, durs, animals, w, h, pad=0.4):
    starts = np.cumsum([0] + durs[:-1])
    total = sum(durs) + pad
    bg = k.make_background(sc["background"], w, h)
    phases = [0.0, 0.37, 0.71]

    def make_frame(t):
        idx = len(durs) - 1
        for i, (s0, d) in enumerate(zip(starts, durs)):
            if t < s0 + d:
                idx = i
                break
        ln = sc["lines"][idx]
        speaking = ln["who"] if t < starts[idx] + durs[idx] else None
        chars = [dict(animal=animals[i]["animal"], action=sc["actions"][i], talking=(speaking == i), phase=phases[j])
                 for j, i in enumerate(sc["stage"])]
        text = ln["text"] if len(ln["text"]) <= 140 else None
        return k.render_frame(bg, chars, t, w, h, caption=text)

    return VideoClip(make_frame, duration=total)


def run(name, helpers):
    gemini, tts = helpers["gemini"], helpers["tts"]
    rng = random.Random()
    day = datetime.date.today()
    kind = os.environ.get("MODE") if os.environ.get("MODE") in ("rhyme", "poem", "story") else rng.choice(["rhyme", "poem", "story"])
    hist = helpers["load_history"](name)
    if os.environ.get("TOPIC"):
        topic = os.environ["TOPIC"]
    elif kind == "rhyme":
        topic = f"Theme: {rng.choice(RHYME_THEMES)}. Main characters: {rng.choice(k.ANIMAL_NAMES)} (and maybe a friend)."
    elif kind == "poem":
        topic = f"Theme: {rng.choice(POEM_THEMES)}."
    else:
        topic = f"Moral: {rng.choice(STORY_MORALS)}. Setting: {rng.choice(PLACES)}. Heroes: baby {rng.choice(k.ANIMAL_NAMES)} and friends."
    out = os.path.join("output", day.isoformat(), name)
    os.makedirs(out, exist_ok=True)

    print(f"[{name}] writing {kind}...")
    story = gemini(build_prompt(kind, topic + " " + helpers["avoid_text"](hist)))
    animals, scenes = clean(story, kind)
    vm = assign_voices(animals, kind)

    print(f"[{name}] voices ({len(scenes)} scenes)...")
    scene_durs, scene_audio = [], []
    for i, sc in enumerate(scenes):
        parts, durs = [], []
        for j, ln in enumerate(sc["lines"]):
            ap = os.path.join(out, f"a{i}_{j}.mp3")
            v = vm[ln["who"]]
            tts(ln["text"], v["voice"], ap, rate=v["rate"], pitch=v["pitch"], fallback=v["fallback"])
            ac = AudioFileClip(ap, fps=44100)
            parts.append(ac)
            parts.append(AudioClip(lambda t: np.zeros((np.size(t), 2)), duration=0.25, fps=44100))
            durs.append(ac.duration + 0.25)
        scene_audio.append(concatenate_audioclips(parts))
        scene_durs.append(durs)

    reps = 2 if kind == "rhyme" else 1
    mood = "happy" if kind == "rhyme" else "calm"

    def assemble(idx_list, w, h, repeat=1):
        clips = []
        for _ in range(repeat):
            for i in idx_list:
                clips.append(make_scene_clip(scenes[i], scene_durs[i], animals, w, h).set_audio(scene_audio[i]))
        final = concatenate_videoclips(clips)
        tune = k.make_tune(os.path.join(out, f"tune_{w}.wav"), final.duration + 1, mood, seed=rng.randint(1, 999))
        mixed = CompositeAudioClip([final.audio, AudioFileClip(tune, fps=44100).volumex(0.13).set_duration(final.duration)])
        return final.set_audio(mixed)

    print(f"[{name}] building short...")
    n_short, acc = 0, 0.0
    for d in scene_durs:
        acc += sum(d); n_short += 1
        if acc >= 25 or n_short >= 4:
            break
    short = assemble(list(range(n_short)), VW, VH).resize((1080, 1920))
    short.write_videofile(os.path.join(out, "short.mp4"), fps=FPS, preset="veryfast", threads=2, audio_codec="aac", logger=None)

    print(f"[{name}] building main video (this takes a while)...")
    full = assemble(list(range(len(scenes))), W, H, repeat=reps)
    full.write_videofile(os.path.join(out, "video.mp4"), fps=FPS, preset="veryfast", threads=2, audio_codec="aac", logger=None)

    k.make_thumbnail(story.get("title", "Kids Fun"), [a["animal"] for a in animals.values()], scenes[0]["background"],
                     os.path.join(out, "thumbnail.jpg"))
    voices = "\n".join(f"{a['name']} ({a['animal']}) = {vm[i]['voice']} {vm[i]['pitch']}" for i, a in animals.items())
    with open(os.path.join(out, "info.txt"), "w", encoding="utf-8") as f:
        f.write(f"TYPE: {kind}\n\nTITLE:\n{story['title']}\n\nDESCRIPTION:\n{story.get('description','')}\n\n"
                f"TAGS:\n{', '.join(story.get('tags', []))}\n\nCHARACTERS AND VOICES (narrator {vm['narrator']['voice']}):\n{voices}\n")
    helpers["save_history"](name, story["title"])
    print(f"[{name}] done ->", out)
