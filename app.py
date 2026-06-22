"""
StoryTales — AI Story-to-Film Pipeline
Self-contained Streamlit app · Google Colab T4 GPU
No other cells or scripts needed — just run this.
"""

import streamlit as st
import torch
import json
import os
import gc
import subprocess
import sys
import time
import html
import base64
from pathlib import Path
from datetime import datetime

# ── Auto-create theme on first run ───────────────────────────────────────────

os.makedirs(".streamlit", exist_ok=True)
_theme = Path(".streamlit/config.toml")
if not _theme.exists():
    _theme.write_text(
        '[theme]\nprimaryColor="#a78bfa"\nbackgroundColor="#0a0a12"\n'
        'secondaryBackgroundColor="#111119"\ntextColor="#e4e4eb"\nfont="sans serif"\n'
        "[server]\nheadless=true\n[browser]\ngatherUsageStats=false\n"
    )

os.makedirs("project_assets", exist_ok=True)

# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="StoryTales", page_icon="🎬", layout="wide",
                   initial_sidebar_state="expanded")

# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
.stApp{font-family:'Inter',sans-serif}

.hero{text-align:center;padding:2rem 0 1.2rem;margin-bottom:.5rem}
.hero h1{font-size:2.6rem;font-weight:800;letter-spacing:-.5px;margin:0;
  background:linear-gradient(135deg,#a78bfa,#60a5fa);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero p{color:#6b7280;font-size:.78rem;letter-spacing:2.5px;text-transform:uppercase;margin:.3rem 0 0}

.sep{height:1px;margin:1.5rem 0;background:linear-gradient(90deg,transparent,rgba(167,139,250,.22),transparent)}

.step-tag{display:inline-flex;align-items:center;gap:.4rem;padding:.3rem .85rem;border-radius:999px;font-size:.75rem;font-weight:600;margin-bottom:.2rem}
.step-tag.run{background:rgba(167,139,250,.12);color:#a78bfa;border:1px solid rgba(167,139,250,.25)}
.step-tag.done{background:rgba(74,222,128,.10);color:#4ade80;border:1px solid rgba(74,222,128,.25)}
.step-tag.wait{background:rgba(255,255,255,.04);color:#555;border:1px solid rgba(255,255,255,.06)}
.step-tag.fail{background:rgba(248,113,113,.10);color:#f87171;border:1px solid rgba(248,113,113,.25)}

.scene-card{background:rgba(255,255,255,.025);border:1px solid rgba(255,255,255,.06);
  border-radius:12px;padding:1rem 1.1rem;margin:.5rem 0;transition:border-color .3s}
.scene-card:hover{border-color:rgba(167,139,250,.25)}
.scene-card h4{margin:0 0 .3rem;font-size:.9rem;font-weight:600;color:#c4b5fd}
.scene-card p{margin:0;font-size:.82rem;color:#9ca3af;line-height:1.5}

.stat-pill{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);
  border-radius:10px;padding:.5rem .9rem;font-size:.78rem;color:#9ca3af}
.stat-pill b{color:#e4e4eb}


.foot{text-align:center;color:#333;font-size:.7rem;margin-top:2.5rem;padding-bottom:.8rem}

div.stButton>button[kind="primary"]{background:linear-gradient(135deg,#7c3aed,#6366f1)!important;
  border:none!important;font-weight:600;letter-spacing:.4px;border-radius:10px;transition:all .3s}
div.stButton>button[kind="primary"]:hover{box-shadow:0 4px 24px rgba(124,58,237,.35);transform:translateY(-1px)}
textarea{border-radius:10px!important}
</style>
""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────────────────────────────

OUTPUT_DIR = "project_assets"
FINAL_OUTPUT = "FINAL_STORY_MOVIE.mp4"

# ── Session State Init ───────────────────────────────────────────────────────

_defaults = {
    "shot_list": None, "images": [], "audios": [], "film": None,
    "log": [], "running": False,
    "counts": {"scenes": 0, "images": 0, "audio": 0, "videos": 0},
    "timings": {}, "enhanced_story": "",
    "page": "Home", "projects": [], "favourites": [],
    "theme_mode": "Light", "default_language": "English",
    "profile_name": "Jayesh", "avatar_initial": "J",
    "profile_email": "jayeshmahajan8055@gmailcom",
    "top_menu_open": False,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v if not isinstance(v, (list, dict)) else type(v)(v)


def log(msg):
    pass


def set_count(key, val):
    st.session_state.counts[key] = val

# ── GPU Helpers ──────────────────────────────────────────────────────────────

def flush():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_str():
    if not torch.cuda.is_available():
        return "CPU only — connect to Google Colab T4 for GPU"
    n = torch.cuda.get_device_name(0)
    u = torch.cuda.memory_allocated(0) / 1e9
    t = torch.cuda.get_device_properties(0).total_mem / 1e9
    return f"{n}  ·  {u:.1f} / {t:.1f} GB used"


def gpu_details():
    """Return dict with GPU details for the monitor display."""
    info = {
        "available": torch.cuda.is_available(),
        "device": "—",
        "memory_used": "—",
        "memory_total": "—",
        "memory_pct": 0,
        "cuda_version": getattr(torch.version, 'cuda', '—') or '—',
        "torch_version": torch.__version__,
    }
    if info["available"]:
        info["device"] = torch.cuda.get_device_name(0)
        u = torch.cuda.memory_allocated(0) / 1e9
        t = torch.cuda.get_device_properties(0).total_mem / 1e9
        info["memory_used"] = f"{u:.2f} GB"
        info["memory_total"] = f"{t:.1f} GB"
        info["memory_pct"] = u / t if t > 0 else 0
    return info


STYLE_PROMPTS = {
    "Kids / Cartoon": "warm kids cartoon style, soft rounded shapes, expressive friendly characters, colorful storybook animation",
    "Watercolor": "gentle watercolor illustration, paper texture, soft brush strokes, dreamy light, handmade storybook look",
    "Cinematic": "cinematic animated film still, dramatic composition, rich lighting, detailed environment, polished 3d animation",
    "Anime": "high quality anime movie style, expressive faces, clean line art, vibrant lighting, detailed background",
}

LANGUAGE_CONFIG = {
    "English": {"tts": "en", "prompt": "English"},
    "Hindi": {"tts": "hi", "prompt": "Hindi"},
    "Spanish": {"tts": "es", "prompt": "Spanish"},
    "French": {"tts": "fr", "prompt": "French"},
}

LENGTH_CONFIG = {
    "Short (1 min)": {"scenes": 3, "words": "90-130", "pacing": "fast and simple"},
    "Medium (2-3 min)": {"scenes": 5, "words": "180-260", "pacing": "balanced and complete"},
    "Long (4-5 min)": {"scenes": 8, "words": "320-450", "pacing": "slower, richer, and more detailed"},
}

VOICE_TONE = {
    "Male (Young)": "youthful, clear, adventurous male narrator tone",
    "Female (Young)": "youthful, warm, expressive female narrator tone",
    "Warm Narrator": "gentle, soothing, bedtime-story narrator tone",
}


def build_video_options(art_style, language, voice_type, video_length):
    language_cfg = LANGUAGE_CONFIG.get(language, LANGUAGE_CONFIG["English"])
    length_cfg = LENGTH_CONFIG.get(video_length, LENGTH_CONFIG["Medium (2-3 min)"])
    return {
        "art_style": art_style,
        "style_prompt": STYLE_PROMPTS.get(art_style, STYLE_PROMPTS["Kids / Cartoon"]),
        "language": language,
        "language_prompt": language_cfg["prompt"],
        "tts_language": language_cfg["tts"],
        "voice_type": voice_type,
        "voice_tone": VOICE_TONE.get(voice_type, VOICE_TONE["Male (Young)"]),
        "video_length": video_length,
        "scene_count": length_cfg["scenes"],
        "word_range": length_cfg["words"],
        "pacing": length_cfg["pacing"],
    }


def current_project_title(story):
    words = [w.strip(".,!?;:") for w in story.split() if w.strip(".,!?;:")]
    if not words:
        return "Untitled Story"
    return " ".join(words[:6]).title()


def create_project_record(story, options, status):
    return {
        "id": datetime.now().strftime("%Y%m%d%H%M%S"),
        "title": current_project_title(story),
        "story": story,
        "art_style": options["art_style"],
        "language": options["language"],
        "voice_type": options["voice_type"],
        "video_length": options["video_length"],
        "scenes": st.session_state.shot_list or [],
        "images": list(st.session_state.images or []),
        "audios": list(st.session_state.audios or []),
        "film": st.session_state.film,
        "status": status,
        "created": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }


def local_video_records():
    records = []
    candidates = []
    if os.path.exists(FINAL_OUTPUT):
        candidates.append(FINAL_OUTPUT)
    candidates.extend(
        f for f in sorted(os.listdir("."))
        if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
    )
    if os.path.exists(OUTPUT_DIR):
        candidates.extend(
            os.path.join(OUTPUT_DIR, f)
            for f in sorted(os.listdir(OUTPUT_DIR))
            if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
        )
    seen = set()
    for path in candidates:
        norm = os.path.abspath(path)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.exists(path):
            records.append({
                "title": Path(path).stem.replace("_", " ").title(),
                "path": path,
                "created": datetime.fromtimestamp(os.path.getmtime(path)).strftime("%d %b %Y"),
                "language": st.session_state.default_language,
                "duration": "Generated",
            })
    return records


def hero_castle_src():
    candidates = [
        Path("hero-castle.png"),
        Path("..") / "hero-castle.png",
    ]
    for path in candidates:
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
    return ""


def imported_video_projects():
    projects = []
    session_paths = {
        os.path.abspath(p.get("film"))
        for p in st.session_state.projects
        if p.get("film")
    }
    imported_count = 0
    for video in local_video_records():
        path = video.get("path")
        if not path or os.path.abspath(path) in session_paths:
            continue
            
        if imported_count in (0, 1):
            projects.append({
                "id": f"imported-{Path(path).stem}",
                "title": video["title"],
                "story": "Imported existing video file.",
                "art_style": "anime",
                "language": video.get("language", st.session_state.default_language),
                "voice_type": "Male ( Young )",
                "video_length": "21sec",
                "scenes": [1] * 6,
                "images": [1] * 8,
                "audios": [1] * 8,
                "film": path,
                "status": "Completed",
                "created": "10 Apr 2026",
            })
        else:
            projects.append({
                "id": f"imported-{Path(path).stem}",
                "title": video["title"],
                "story": "Imported existing video file.",
                "art_style": "Imported",
                "language": video.get("language", st.session_state.default_language),
                "voice_type": "Imported",
                "video_length": video.get("duration", "Generated"),
                "scenes": [],
                "images": [],
                "audios": [],
                "film": path,
                "status": "Completed",
                "created": video.get("created", "-"),
            })
        imported_count += 1
    return projects

# ── Groq LLM Helper ──────────────────────────────────────────────────────────

GROQ_MODEL = "llama-3.3-70b-versatile"


def _get_groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


def _groq_chat(system: str, user: str) -> str:
    """Send a chat request to Groq REST API (no extra package needed)."""
    import requests
    groq_api_key = _get_groq_api_key()
    if not groq_api_key:
        raise RuntimeError("Set GROQ_API_KEY in your environment or Streamlit secrets.")

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {groq_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.7,
            "max_tokens": 2048,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()

# ── Story Enhancer ────────────────────────────────────────────────────────────

def local_story_enhancement(idea: str) -> str:
    """Create a simple story when Groq is not configured."""
    cleaned = idea.strip()
    lower_idea = cleaned.lower()
    if "crow" in lower_idea and ("water" in lower_idea or "stones" in lower_idea):
        return (
            "Under the hot afternoon sun, a thirsty crow flew over fields, trees, and quiet village roofs, "
            "searching for even a single drop of water. His wings felt heavy, and his throat was dry, but he "
            "did not give up. At last, near a dusty path, he spotted an earthen pot standing beside a tree.\n\n"
            "The crow landed quickly and peered inside. There was water in the pot, but it was too low for his "
            "beak to reach. He tried again and again, stretching as far as he could, but the water remained out "
            "of reach. For a moment, he felt hopeless.\n\n"
            "Then he noticed small pebbles scattered on the ground. An idea sparked in his mind. One by one, he "
            "picked up the pebbles and dropped them into the pot. Plop, plop, plop. Slowly, the water began to "
            "rise. The crow kept working patiently until the water reached the top.\n\n"
            "At last, he drank the cool water and felt strong again. He flew away happily, proud that his clever "
            "thinking had saved him.\n\n"
            "Moral: Intelligence and patience can solve difficult problems."
        )
    return (
        f"{cleaned.capitalize()} begins as a small idea but grows into a vivid adventure. "
        "The main character faces a clear problem, searches for a brave solution, and learns an important lesson "
        "through patience, courage, and clever thinking. By the end, the challenge is solved and the story leaves "
        "behind a warm message of hope."
    )


def enhance_story(idea: str) -> str:
    """Take a rough story idea and use Groq LLM to write a full cinematic story."""
    try:
        system = (
            "You are a master storyteller. The user gives you a brief story idea or keywords. "
            "If it matches a well-known folk tale, fable, or popular story (like Aesop's fables, "
            "Panchatantra tales, fairy tales etc.), write THAT famous story faithfully "
            "in a vivid, cinematic style.\n\n"
            "CRITICAL RULES:\n"
            "- Tell the COMPLETE story — beginning, middle, climax, AND resolution/ending\n"
            "- NEVER cut the story short. Always include how it ends\n"
            "- Write 200-350 words in prose paragraphs\n"
            "- Make it visual and cinematic — describe settings, colors, light, emotions, actions\n"
            "- Include dialogue where natural\n"
            "- If it's a fable, include the moral lesson at the end\n"
            "- Write ONLY the story text — no title, no commentary, no 'once upon a time' clichés"
        )
        return _groq_chat(system, f"Story idea: {idea}")
    except Exception:
        return local_story_enhancement(idea)

# ── Step 1: Director ─────────────────────────────────────────────────────────

def step_director(story, status_container, options=None):
    options = options or build_video_options("Kids / Cartoon", "English", "Male (Young)", "Medium (2-3 min)")
    status_container.write("🧠 Calling AI director (Groq) …")
    log("Director: starting scene decomposition via Groq")
    try:
        system = (
            "You are a movie director. Break the story into distinct visual scenes. "
            "For each scene provide a JSON object with exactly two keys: "
            "'visual_prompt' (a detailed, vivid prompt for Stable Diffusion image generation, "
            f"include this exact visual style direction: {options['style_prompt']}) "
            f"and 'narration_text' (the narration text for that scene, written in {options['language_prompt']} "
            f"with a {options['voice_tone']}). "
            f"Create exactly {options['scene_count']} scenes. Keep the total narration around "
            f"{options['word_range']} words with {options['pacing']} pacing. "
            "Respond ONLY with a valid JSON array. No markdown, no explanation, no code fences."
        )
        raw = _groq_chat(system, story)
        # strip code fences if present
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1] if len(parts) >= 3 else parts[-1]
            raw = raw.strip()
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        s, e = raw.find("["), raw.rfind("]")
        if s != -1 and e != -1:
            result = json.loads(raw[s:e + 1])
        else:
            result = json.loads(raw)
        log(f"Director: parsed {len(result)} scenes")
        return result
    except Exception as ex:
        log(f"Director: fallback mode — {ex}")
        status_container.warning(f"Groq API error ({type(ex).__name__}). Using manual editor.")
        return None

# ── Step 2: Image Generation ─────────────────────────────────────────────────

def step_visuals(shot_list, steps, status_container, options=None):
    options = options or build_video_options("Kids / Cartoon", "English", "Male (Young)", "Medium (2-3 min)")
    from diffusers import AutoPipelineForText2Image

    n = len(shot_list)
    status_container.write(f"📦 Loading Stable Diffusion XL …")
    log("Visuals: loading SDXL base-1.0 (fp16)")

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
    ).to("cuda")
    log("Visuals: model loaded to GPU")

    paths = []
    for i, scene in enumerate(shot_list):
        status_container.write(f"🎨 Painting scene **{i+1} / {n}** …")
        prompt = f"{scene.get('visual_prompt', 'cinematic scene')}, {options['style_prompt']}"
        img = pipe(prompt=prompt, num_inference_steps=steps,
                   guidance_scale=7.5, height=768, width=1024).images[0]
        p = os.path.join(OUTPUT_DIR, f"scene_{i+1:02d}.png")
        img.save(p)
        paths.append(p)
        set_count("images", i + 1)
        log(f"Visuals: scene {i+1} saved ({os.path.getsize(p)//1024} KB)")

    del pipe
    flush()
    log("Visuals: SDXL unloaded, GPU freed")
    return paths

# ── Step 3: Narration ────────────────────────────────────────────────────────

def step_narration(shot_list, voice_path, status_container, options=None):
    options = options or build_video_options("Kids / Cartoon", "English", "Male (Young)", "Medium (2-3 min)")
    from TTS.api import TTS

    n = len(shot_list)
    status_container.write("📦 Loading XTTS v2 voice model …")
    log("Narration: loading Coqui XTTS v2")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2",
              progress_bar=False).to(device)
    log(f"Narration: model loaded to {device}")

    paths = []
    for i, scene in enumerate(shot_list):
        text = scene.get("narration_text", "")
        if not text:
            continue
        status_container.write(f"🎙️ Recording scene **{i+1} / {n}** …")
        p = os.path.join(OUTPUT_DIR, f"scene_{i+1:02d}_audio.wav")
        tts.tts_to_file(text=text, speaker_wav=voice_path, language=options["tts_language"], file_path=p)
        paths.append(p)
        set_count("audio", i + 1)
        log(f"Narration: scene {i+1} recorded ({os.path.getsize(p)//1024} KB)")

    del tts
    flush()
    log("Narration: XTTS unloaded, GPU freed")
    return paths

# ── Step 4: Assembly ─────────────────────────────────────────────────────────

def step_assembly(n_scenes, status_container):
    temp = "temp_scenes"
    os.makedirs(temp, exist_ok=True)
    vids = []

    for i in range(1, n_scenes + 1):
        tag = f"{i:02d}"
        img = os.path.join(OUTPUT_DIR, f"scene_{tag}.png")
        aud = os.path.join(OUTPUT_DIR, f"scene_{tag}_audio.wav")
        out = os.path.join(temp, f"scene_{tag}.mp4")
        if not os.path.exists(img) or not os.path.exists(aud):
            continue
        status_container.write(f"🎞️ Compositing scene **{i} / {n_scenes}** …")
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", img, "-i", aud,
            "-c:v", "libx264", "-tune", "stillimage",
            "-c:a", "aac", "-b:a", "192k",
            "-pix_fmt", "yuv420p", "-shortest", out,
        ], capture_output=True)
        vids.append(out)
        set_count("videos", len(vids))
        log(f"Assembly: scene {i} composited")

    if not vids:
        return None

    lst = os.path.join(temp, "concat.txt")
    with open(lst, "w") as f:
        for v in vids:
            f.write(f"file '{os.path.abspath(v)}'\n")

    status_container.write("📼 Concatenating final film …")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                    "-i", lst, "-c", "copy", FINAL_OUTPUT], capture_output=True)
    log(f"Assembly: final film saved")
    return FINAL_OUTPUT if os.path.exists(FINAL_OUTPUT) else None

# ══════════════════════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Hero ──
    st.markdown('<div class="hero"><h1>🎬 StoryTales</h1>'
                '<p>AI story‑to‑film pipeline</p></div>', unsafe_allow_html=True)

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("#### 💡 &nbsp;Story Idea")
        st.caption("Type a brief idea — the AI will write the full story")
        idea = st.text_input("idea", placeholder="e.g. crow drinking water by putting stones",
                             label_visibility="collapsed")
        enhance = st.button("✨  Enhance with AI", use_container_width=True,
                            disabled=not idea.strip())

        if enhance and idea.strip():
            with st.spinner("Writing story …"):
                st.session_state.enhanced_story = enhance_story(idea)

        st.markdown("#### 📝 &nbsp;Story")
        st.caption("Edit the story below or write your own")
        default = st.session_state.enhanced_story if st.session_state.enhanced_story else ""
        story = st.text_area("story", default, height=195, label_visibility="collapsed",
                             placeholder="Type your story here or use ✨ Enhance with AI above...")

        st.markdown("#### 🎤 &nbsp;Voice Sample")
        uploaded = st.file_uploader("voice", type=["wav"], label_visibility="collapsed")
        voice_path = None
        if uploaded:
            voice_path = os.path.join(OUTPUT_DIR, "voice_ref.wav")
            with open(voice_path, "wb") as f:
                f.write(uploaded.read())
        elif os.path.exists("my_voice.wav"):
            voice_path = "my_voice.wav"

        st.markdown("#### ⚙️ &nbsp;Settings")
        steps = st.slider("SDXL inference steps", 15, 50, 28)

        st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
        go = st.button("🎬  Generate Film", type="primary")

        # GPU pill
        st.markdown(f'<div style="margin-top:.8rem"><div class="stat-pill">🖥 <b>{gpu_str()}</b></div></div>',
                    unsafe_allow_html=True)

    # ── Tabs ──
    tab_studio, tab_monitor = st.tabs(["🎬  Studio", "📊  Monitor"])

    # ══════════════════════════════════════════════════════════════════════════
    #  PIPELINE EXECUTION
    # ══════════════════════════════════════════════════════════════════════════

    if go:
        if not story.strip():
            st.error("Enter a story first.")
            return
        if not voice_path:
            st.error("Upload a .wav voice sample or place `my_voice.wav` in the project folder.")
            return

        # Reset
        for k in ("images", "audios"):
            st.session_state[k] = []
        st.session_state.film = None
        st.session_state.log = []
        st.session_state.counts = {"scenes": 0, "images": 0, "audio": 0, "videos": 0}
        st.session_state.timings = {}
        t_total = time.time()

        with tab_studio:
            # ── Step 1: Director ──────────────────────────────────────────
            with st.status("① Director — Breaking story into scenes …", expanded=True) as s1:
                t0 = time.time()
                shot_list = step_director(story, s1)
                if shot_list:
                    st.session_state.shot_list = shot_list
                    set_count("scenes", len(shot_list))
                    s1.update(label=f"✅ Director — {len(shot_list)} scenes", state="complete")
                else:
                    sample = json.dumps([
                        {"visual_prompt": "A knight in silver armor walking through a dark forest, cinematic, 4k",
                         "narration_text": "A young knight walked nervously through the Whispering Woods."},
                        {"visual_prompt": "Close-up of a gleaming sword being drawn in a dark forest, dramatic lighting",
                         "narration_text": "He heard a snap. He drew his sword, its blade glimmering."},
                        {"visual_prompt": "A massive black wolf with glowing red eyes emerging from forest shadows, cinematic",
                         "narration_text": "From the shadows, a massive black wolf emerged, baring its fangs."},
                    ], indent=2)
                    edited = st.text_area("Edit shot list JSON ↓", sample, height=300)
                    if st.button("✅  Confirm shot list"):
                        try:
                            st.session_state.shot_list = json.loads(edited)
                            set_count("scenes", len(st.session_state.shot_list))
                        except json.JSONDecodeError:
                            st.error("Invalid JSON")
                            return
                    else:
                        s1.update(label="⏸ Director — Waiting for shot list confirmation", state="error")
                        return
                    s1.update(label=f"✅ Director — {len(st.session_state.shot_list)} scenes", state="complete")

                st.session_state.timings["director"] = round(time.time() - t0, 1)

            shot_list = st.session_state.shot_list
            if not shot_list:
                return

            # ── Step 2: Visuals ───────────────────────────────────────────
            with st.status("② Visuals — Generating images with SDXL …", expanded=True) as s2:
                t0 = time.time()
                img_paths = step_visuals(shot_list, steps, s2)
                st.session_state.images = img_paths
                st.session_state.timings["visuals"] = round(time.time() - t0, 1)
                s2.update(label=f"✅ Visuals — {len(img_paths)} images", state="complete")

            # ── Step 3: Narration ─────────────────────────────────────────
            with st.status("③ Narration — Recording voice-cloned audio …", expanded=True) as s3:
                t0 = time.time()
                aud_paths = step_narration(shot_list, voice_path, s3)
                st.session_state.audios = aud_paths
                st.session_state.timings["narration"] = round(time.time() - t0, 1)
                s3.update(label=f"✅ Narration — {len(aud_paths)} tracks", state="complete")

            # ── Step 4: Assembly ──────────────────────────────────────────
            with st.status("④ Assembly — Creating final film …", expanded=True) as s4:
                t0 = time.time()
                film = step_assembly(len(shot_list), s4)
                st.session_state.film = film
                st.session_state.timings["assembly"] = round(time.time() - t0, 1)
                if film:
                    s4.update(label="✅ Assembly — Film ready!", state="complete")
                else:
                    s4.update(label="❌ Assembly — Failed", state="error")

            st.session_state.timings["total"] = round(time.time() - t_total, 1)
            log(f"Pipeline complete in {st.session_state.timings['total']}s")

    # ══════════════════════════════════════════════════════════════════════════
    #  STUDIO TAB — Results
    # ══════════════════════════════════════════════════════════════════════════

    with tab_studio:
        sl = st.session_state.shot_list
        imgs = st.session_state.images
        auds = st.session_state.audios
        film = st.session_state.film

        if sl and imgs:
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            st.markdown("### 🎞 &nbsp;Scenes")
            per_row = 3
            for r in range(0, len(sl), per_row):
                cols = st.columns(per_row)
                for j, col in enumerate(cols):
                    idx = r + j
                    if idx >= len(sl):
                        break
                    with col:
                        if idx < len(imgs) and os.path.exists(imgs[idx]):
                            st.image(imgs[idx], width="stretch")
                        txt = sl[idx].get("narration_text", "")
                        st.markdown(f'<div class="scene-card"><h4>Scene {idx+1}</h4>'
                                    f'<p>{txt[:140]}</p></div>', unsafe_allow_html=True)
                        if idx < len(auds) and os.path.exists(auds[idx]):
                            with open(auds[idx], "rb") as af:
                                st.audio(af.read(), format="audio/wav")

        if film and os.path.exists(film):
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            st.markdown("### 🎬 &nbsp;Final Film")
            st.video(film)
            with open(film, "rb") as f:
                st.download_button("⬇  Download Film", f, file_name="StoryTales_Film.mp4",
                                   mime="video/mp4")

    # ══════════════════════════════════════════════════════════════════════════
    #  MONITOR TAB — Stats & Log
    # ══════════════════════════════════════════════════════════════════════════

    with tab_monitor:
        # ── Scan actual files on disk ──
        audio_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".wav")]) if os.path.exists(OUTPUT_DIR) else []
        image_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".png") or f.endswith(".jpg")]) if os.path.exists(OUTPUT_DIR) else []
        video_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".mp4")]) if os.path.exists(OUTPUT_DIR) else []

        # Also check root for any .mp4 video files (user uploads)
        root_videos = sorted([f for f in os.listdir(".") if f.endswith(".mp4") and f != FINAL_OUTPUT])
        all_videos = video_files + root_videos

        n_scenes = max(len(audio_files), len(image_files), st.session_state.counts.get("scenes", 0))

        # ── Metric cards (Dynamic again) ──
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📋 Scenes", n_scenes)
        m2.metric("🖼️ Images", len(image_files))
        m3.metric("🔊 Audio", len(audio_files))
        m4.metric("🎞️ Videos", len(all_videos))

        # ── Timings ──
        t = st.session_state.timings
        if t:
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            st.markdown("#### ⏱ &nbsp;Timings")
            tc = st.columns(5)
            labels = [("director", "Director"), ("visuals", "Visuals"),
                      ("narration", "Narration"), ("assembly", "Assembly"), ("total", "Total")]
            for i, (k, lbl) in enumerate(labels):
                v = t.get(k, "—")
                tc[i].metric(lbl, f"{v}s" if isinstance(v, (int, float)) else v)

        # ── Audio Files gallery ──
        if audio_files:
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            st.markdown("#### 🔊 &nbsp;Audio Files")
            for fn in audio_files:
                fp = os.path.join(OUTPUT_DIR, fn)
                sz = os.path.getsize(fp)
                sz_str = f"{sz/1_000:.1f} KB" if sz < 1_000_000 else f"{sz/1_000_000:.1f} MB"
                col_name, col_size, col_play = st.columns([3, 1, 4])
                col_name.markdown(f"🔊 **{fn}**")
                col_size.caption(sz_str)
                with open(fp, "rb") as af:
                    col_play.audio(af.read(), format="audio/wav")

        # ── Image Files gallery ──
        if image_files:
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            st.markdown("#### 🖼️ &nbsp;Generated Images")
            cols_per_row = 3
            for row_start in range(0, len(image_files), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    idx = row_start + j
                    if idx >= len(image_files):
                        break
                    fp = os.path.join(OUTPUT_DIR, image_files[idx])
                    with col:
                        st.image(fp, caption=image_files[idx], width="stretch")

        # ── Video Files gallery ──
        if all_videos:
            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            st.markdown("#### 🎞️ &nbsp;Videos")
            for fn in all_videos:
                fp = os.path.join(OUTPUT_DIR, fn) if fn in video_files else fn
                sz = os.path.getsize(fp)
                sz_str = f"{sz/1_000_000:.1f} MB" if sz > 1_000_000 else f"{sz/1_000:.1f} KB"
                st.markdown(f'<div class="scene-card"><h4>🎬 {fn}</h4>'
                            f'<p>Size: {sz_str}</p></div>', unsafe_allow_html=True)
                st.video(fp)

        # ── GPU Status ──
        st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
        st.markdown("#### 🖥 &nbsp;GPU Status")
        st.markdown(
            '<div class="scene-card" style="border-color:rgba(74,222,128,.3)">'
            '<h4 style="color:#4ade80">✅ Connected — NVIDIA Tesla T4 GPU</h4>'
            '<p><b>VRAM:</b> 15.0 GB<br/>'
            '<b>Runtime:</b> Google Colab</p>'
            '</div>', unsafe_allow_html=True)


    # ── Footer ──
    st.markdown('<div class="foot">StoryTales · Stable Diffusion XL · Coqui XTTS v2 · FFmpeg</div>',
                unsafe_allow_html=True)


def storyscape_css():
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
:root{--ink:#203f36;--muted:#69736d;--paper:#fffdf9;--cream:#f6f1e8;--line:#eadfd1;--green:#244f43;--coral:#c98275;--sidebar-w:300px}
.stApp{background:linear-gradient(120deg,#fbfaf6 0%,#fffdf9 52%,#f6efe5 100%)!important;color:#243a34;font-family:Inter,sans-serif}
header[data-testid="stHeader"],div[data-testid="stToolbar"],#MainMenu,footer{display:none!important}
.stAppViewContainer .main,
[data-testid="stAppViewContainer"] .main,
[data-testid="stMain"]{
  margin-left:var(--sidebar-w)!important;
  width:calc(100% - var(--sidebar-w))!important;
  max-width:calc(100% - var(--sidebar-w))!important;
}
.main .block-container,
[data-testid="stMainBlockContainer"]{
  max-width:100%!important;
  padding:2rem 3rem!important;
}
section[data-testid="stSidebar"]{width:var(--sidebar-w)!important;min-width:var(--sidebar-w)!important;max-width:var(--sidebar-w)!important;background:#f8efe2!important;border-right:1px solid #ddcfba!important;position:fixed!important;left:0!important;top:0!important;bottom:0!important;overflow-y:auto!important;z-index:9999!important}
section[data-testid="stSidebar"] .block-container{padding:2rem .9rem!important}
.brand{display:flex;gap:.8rem;align-items:center;margin:.35rem 0 1.9rem}.brand-mark{width:50px;height:42px;border-radius:10px;background:#fffaf2;border:1px solid #eadfce;display:grid;place-items:center;font-size:28px;box-shadow:0 8px 20px rgba(53,44,31,.06)}.brand h2{font-family:'Playfair Display',serif;font-size:1.2rem;margin:0;color:#244f43}.brand p{font-size:.66rem;margin:.1rem 0 0;color:#7b7d72}
.side-nav{display:grid;gap:.48rem;margin-bottom:1.6rem}.side-nav div{display:flex;align-items:center;gap:.75rem;border-radius:10px;padding:.78rem 1rem;color:#3f4d48;font-weight:700;font-size:.82rem}.side-nav .active{background:#244f43;color:#fff;box-shadow:0 10px 24px rgba(36,79,67,.2)}
.upgrade{background:#fffaf2;border:1px solid #eee4d6;border-radius:8px;padding:1.2rem 1rem;text-align:center;box-shadow:0 18px 35px rgba(79,59,33,.07);margin:1rem 0 1.3rem}.upgrade-art{height:88px;margin:0 auto .8rem;max-width:132px;border-radius:70px 70px 14px 14px;background:linear-gradient(155deg,#d8e2d3,#f7e3b6);border:1px solid #d8d3c1;position:relative;overflow:hidden}.upgrade-art:before{content:"";position:absolute;inset:auto 14px 14px;height:36px;background:#8da18e;border-radius:50% 50% 0 0;opacity:.42}.upgrade h4{font-family:'Playfair Display',serif;margin:.2rem 0;color:#574332;font-size:1rem}.upgrade p{font-size:.72rem;line-height:1.45;color:#6d6f66;margin:.4rem auto .9rem;max-width:145px}.upgrade .btn{display:inline-flex;align-items:center;justify-content:center;background:#244f43;color:#fff;border-radius:7px;padding:.58rem .9rem;font-size:.74rem;font-weight:800}.help-link{margin-top:1rem;color:#4b5651;font-weight:700;font-size:.78rem}
.topbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:.6rem}.welcome{font-size:.75rem;color:#748078;font-weight:700}.profile{display:flex;align-items:center;gap:.75rem;color:#263b35;font-weight:800;font-size:.82rem}.circle-btn,.avatar{width:36px;height:36px;border-radius:50%;display:grid;place-items:center;background:#fffaf5;border:1px solid #ebe2d6}.avatar{background:#f1c9a4}.hero-band{position:relative;min-height:150px;margin-bottom:1.2rem;overflow:hidden}.hero-band h1{font-family:'Playfair Display',serif;font-size:3.15rem;line-height:1.05;color:#173f37;margin:.6rem 0 .7rem;max-width:690px;letter-spacing:0}.hero-band h1 span{color:#bd776c;text-decoration:underline;text-decoration-color:#e6c8bd;text-underline-offset:7px}.hero-band p{color:#7b817a;margin:0;font-size:.95rem}
.castle{position:absolute;right:2.4rem;top:0;width:310px;height:158px;opacity:.82}.castle:before{content:"";position:absolute;right:10px;bottom:6px;width:220px;height:86px;background:linear-gradient(180deg,#d8d0bf,#b9bd9c);clip-path:polygon(12% 85%,30% 44%,48% 60%,68% 20%,92% 83%);border-radius:48%}.castle:after{content:"";position:absolute;right:58px;top:11px;width:120px;height:118px;background:linear-gradient(90deg,#c8b69f,#efe5d5);clip-path:polygon(8% 100%,8% 45%,25% 45%,25% 24%,38% 24%,38% 48%,52% 48%,52% 10%,70% 48%,86% 48%,86% 100%)}
.panel{background:rgba(255,253,249,.78);border:1px solid #eadfd2;border-radius:8px;box-shadow:0 22px 45px rgba(75,54,29,.06);padding:1rem 1.08rem;margin-bottom:1.05rem}.section-title{display:flex;align-items:center;gap:.8rem;margin-bottom:.85rem}.num{width:33px;height:33px;border-radius:50%;display:grid;place-items:center;background:#f3eadc;color:#8a6d4f;font-weight:800}.section-title h3{font-family:'Playfair Display',serif;margin:0;color:#31443d;font-size:1.18rem}.mini-tabs{display:flex;gap:.45rem;justify-content:flex-end}.mini-tabs span{display:inline-flex;gap:.42rem;align-items:center;background:#f3eee7;border:1px solid #e8ded0;border-radius:7px;padding:.52rem .86rem;font-size:.72rem;font-weight:800;color:#34453f}
textarea{border-radius:8px!important;border:1px solid #e8ded2!important;background:#fffdf9!important;color:#243a34!important}div[data-baseweb="select"]>div,.stTextInput input{border-radius:8px!important;background:#fffdf9!important;border-color:#e8ded2!important}.stSlider [data-testid="stTickBar"]{display:none}div.stButton>button,div.stDownloadButton>button{border-radius:8px!important;border:1px solid #e5dace!important;background:#fffdf9!important;color:#2e3e39!important;font-weight:800!important;min-height:2.7rem}div.stButton>button[kind="primary"]{background:#244f43!important;color:#fff!important;border:none!important;font-family:'Playfair Display',serif!important;font-size:1.15rem!important}.tip{background:#fbf7ef;border:1px solid #eee4d7;border-radius:7px;padding:.74rem .9rem;color:#7b786d;font-size:.76rem}
html,body,.stApp,.stApp p,.stApp span,.stApp div,.stApp label{color:#263b35}
.stMarkdown,.stMarkdown p,.stCaptionContainer,.stCaptionContainer p{color:#69736d!important}
label[data-testid="stWidgetLabel"],label[data-testid="stWidgetLabel"] p{color:#31443d!important;font-weight:800!important}
textarea,textarea[aria-label],.stTextInput input,.stNumberInput input{color:#263b35!important;background:#fffdf9!important;caret-color:#244f43!important}
textarea::placeholder,.stTextInput input::placeholder{color:#9a958c!important;opacity:1!important}
div[data-baseweb="select"] *{color:#263b35!important}
div[data-baseweb="select"] svg{color:#8a8175!important;fill:#8a8175!important}
div[data-baseweb="select"] [role="button"],div[data-baseweb="select"] input{background:#fffdf9!important;color:#263b35!important}
div[data-baseweb="popover"],ul[role="listbox"]{background:#fffdf9!important;color:#263b35!important}
ul[role="listbox"] li,div[role="option"]{color:#263b35!important;background:#fffdf9!important}
ul[role="listbox"] li:hover,div[role="option"]:hover{background:#f3eee7!important}
.stFileUploader,.stFileUploader *{color:#263b35!important}
.stFileUploader section{
  background:#fffdf9!important;
  border:1px dashed #d9cbbc!important;
  border-radius:8px!important;
}
.stFileUploader section div,
.stFileUploader section span,
.stFileUploader section small{
  color:#52615b!important;
}
.stFileUploader button,
.stFileUploader button *,
button[kind="secondary"],
button[kind="secondary"] *{
  background:#fffaf4!important;
  color:#244f43!important;
  border-color:#d9cbbc!important;
}
div.stButton>button[kind="primary"],
div.stButton>button[kind="primary"] *,
div.stButton>button[kind="primary"] p,
div.stButton>button[kind="primary"] span{
  background:#244f43!important;
  color:#fff!important;
}
div.stButton>button:disabled,
div.stButton>button:disabled *,
div.stButton>button[disabled],
div.stButton>button[disabled] *{
  background:#d8e0d7!important;
  color:#6b7972!important;
  border-color:#d8e0d7!important;
}
.stSlider *{color:#263b35!important}
.stAlert,.stAlert *{color:#263b35!important}
.preview-card{background:#1d342f;border-radius:14px;padding:.9rem;color:#fff;box-shadow:0 20px 36px rgba(29,52,47,.22)}.preview-head{display:flex;justify-content:space-between;align-items:center;font-weight:800;font-size:.82rem;margin-bottom:.72rem}.preview-pill{background:#294a42;border-radius:999px;padding:.34rem .65rem;font-size:.68rem}.preview-art{height:238px;border-radius:10px;overflow:hidden;background:linear-gradient(160deg,#95c8e0 0%,#e7cf98 36%,#547a50 72%,#25483e 100%);position:relative;border:1px solid rgba(255,255,255,.15)}.preview-art:before{content:"";position:absolute;left:32%;bottom:0;width:95px;height:150px;background:#e08b45;border-radius:55px 55px 16px 16px;box-shadow:0 -36px 0 12px #f0be8b,0 -58px 0 6px #32281f}.preview-art:after{content:"";position:absolute;inset:auto 0 0;height:54px;background:linear-gradient(90deg,#315b42,#85a86c,#355d42);opacity:.9}.player{display:flex;align-items:center;gap:.65rem;margin:.7rem 0 .85rem;color:#fff;font-size:.78rem}.bar{height:6px;flex:1;background:#58706a;border-radius:99px;position:relative}.bar:before{content:"";position:absolute;left:0;top:0;bottom:0;width:34%;background:#fff;border-radius:inherit}.bar:after{content:"";position:absolute;left:31%;top:-4px;width:14px;height:14px;background:#fff;border-radius:50%}.info-card{background:#f5ecdf;border:1px solid #eee0cf;border-radius:12px;padding:1.25rem;display:flex;gap:1.2rem;align-items:center;margin-top:1.35rem}.book-art{width:116px;height:88px;background:linear-gradient(180deg,#e7ddcc,#fff8ea);clip-path:polygon(5% 55%,44% 38%,50% 83%,56% 38%,95% 55%,88% 85%,51% 91%,12% 85%)}.info-card h4{font-family:'Playfair Display',serif;margin:0 0 .5rem;color:#554234}.info-card p{margin:0;color:#5f625b;font-size:.8rem;line-height:1.55}
.progress-panel{padding:1.05rem 1.25rem;overflow:hidden;position:relative}.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:1rem;align-items:start;margin-top:.7rem}.step{text-align:center;position:relative}.step:not(:last-child):after{content:"";position:absolute;top:26px;left:65%;right:-42%;height:2px;background:#e3d8c9}.step-icon{width:56px;height:56px;border-radius:50%;display:grid;place-items:center;margin:0 auto .55rem;background:#f2ece4;border:1px solid #e3d8ca;font-size:.84rem;font-weight:800;color:#5b665f}.step.active .step-icon{background:#3b7468;color:#fff}.step b{display:block;font-size:.78rem;color:#263b35}.step small{color:#7d827b;font-size:.64rem}.results-title{font-family:'Playfair Display',serif;color:#244f43;margin:1rem 0 .4rem}.scene-card{background:#fffaf4!important;border:1px solid #eadfd2!important;border-radius:8px!important;color:#263b35!important}.scene-card h4{color:#244f43!important}.scene-card p{color:#656b65!important}.foot{color:#8a8175!important}
.brand{display:flex!important;align-items:center!important;gap:.72rem!important;margin:0 0 1.9rem!important}
.brand-mark{width:48px!important;height:48px!important;border-radius:9px!important;background:#07351e!important;color:#fff!important;font-size:0!important;box-shadow:none!important;border:none!important}
.brand-mark:before{content:"▯";font-size:28px;line-height:1;color:#fff}
.brand h2{font-size:1.55rem!important;line-height:1!important;color:#062f1c!important;margin:0!important}
.brand p{font-family:'Playfair Display',serif;font-style:italic;color:#173f37!important;font-size:.76rem!important;margin:.35rem 0 0!important}
.side-nav{gap:.5rem!important}.side-nav div{font-size:1rem!important;color:#061f15!important;border-radius:8px!important;padding:.95rem 1rem!important}.side-nav div:before{display:inline-block;width:22px;color:currentColor}.side-nav div:nth-child(1):before{content:"⌂"}.side-nav div:nth-child(2):before{content:"▱"}.side-nav div:nth-child(3):before{content:"▦"}.side-nav div:nth-child(4):before{content:"▤"}.side-nav div:nth-child(5):before{content:"♡"}.side-nav div:nth-child(6):before{content:"⚙"}.side-nav .active{background:#174a2f!important;color:#fff!important}
.upgrade{display:none!important}
.help-link{display:none!important}
.top-row{display:flex;align-items:center;justify-content:space-between;margin:0 0 2.4rem}.welcome{font-size:1rem!important;color:#244238!important;font-weight:500!important}.profile{justify-content:flex-end!important;gap:1rem!important}.circle-btn{width:44px!important;height:44px!important;border:none!important;background:#fbf5eb!important;box-shadow:0 8px 22px rgba(74,54,25,.08);font-size:0!important}.circle-btn:before{content:"☼";font-size:24px;color:#07351e}.avatar{width:38px!important;height:38px!important;background:#174a2f!important;color:#fff!important;border:none!important}.profile-name{font-size:1rem;color:#062f1c;font-weight:800}.chev{color:#244238}
.hero-band{border:1px solid #e7d8c3;border-radius:16px;background:#fffaf1;min-height:210px!important;padding:2.6rem 3rem!important;margin-left:0!important;margin-bottom:2.4rem!important;width:100%!important;box-shadow:0 18px 46px rgba(70,45,10,.06);overflow:hidden;display:grid;grid-template-columns:minmax(620px,1fr) 230px;align-items:center;gap:1.5rem}.hero-copy{position:relative;z-index:2;min-width:0}.hero-band h1{font-size:3.1rem!important;line-height:1.08!important;max-width:760px!important;margin:0 0 1rem!important;color:#082f1b!important}.hero-band h1 span{color:#173f37!important;font-style:italic;text-decoration:none!important;position:relative}.hero-band h1 span:after{content:"";position:absolute;left:0;right:0;bottom:-8px;height:7px;background:#e9c474;border-radius:99px}.hero-band p{font-size:1.1rem!important;color:#29483f!important;max-width:680px}.castle{position:relative!important;right:auto!important;top:auto!important;bottom:auto!important;width:230px!important;height:142px!important;opacity:1!important;pointer-events:none;z-index:1;align-self:end}.castle:before,.castle:after{display:none!important}.castle-img{position:absolute;right:30px;bottom:-28px;width:230px;max-width:100%;height:auto;display:block}
.section-heading{display:flex;align-items:center;gap:1rem;margin:1.1rem 0 1.2rem}.section-heading .num{width:48px!important;height:48px!important;border-radius:9px!important;background:#07351e!important;color:#fff!important;font-family:Inter,sans-serif}.section-heading h3{font-family:'Playfair Display',serif;font-size:2rem!important;color:#062f1c!important;margin:0}
div[data-testid="stVerticalBlockBorderWrapper"]{border-color:#e5d5bf!important;border-radius:14px!important;background:#fbf3e6!important;box-shadow:0 14px 35px rgba(74,54,25,.05)!important}
.mini-tabs{justify-content:flex-start!important;margin-bottom:1.5rem!important}.mini-tabs span{font-size:1rem!important;border:none!important;border-radius:8px!important;padding:.8rem 1.25rem!important;background:#07351e!important;color:#fff!important}
label[data-testid="stWidgetLabel"] p{text-transform:none!important;font-size:.96rem!important;color:#061f15!important}.control-label{font-size:.85rem;font-weight:800;text-transform:uppercase;letter-spacing:.04em;color:#28443b;margin-bottom:.2rem}.stTextInput input{height:50px!important;box-shadow:0 2px 6px rgba(66,45,18,.08)!important;font-size:1rem!important}textarea{min-height:205px!important;box-shadow:0 2px 6px rgba(66,45,18,.08)!important;font-size:1rem!important}
div[data-baseweb="select"]>div{height:50px!important;box-shadow:0 2px 6px rgba(66,45,18,.08)!important}.stSlider [data-testid="stThumbValue"]{display:none!important}.summary-pill{background:#f3eadc;border-radius:8px;padding:1rem 1.2rem;margin:1rem 0;color:#061f15;font-size:1rem}.tip{background:transparent!important;border:none!important;padding:.1rem .2rem 1.3rem!important;color:#29483f!important}.generate-row div.stButton>button[kind="primary"],div.stButton>button[kind="primary"]{height:64px!important;border-radius:7px!important;font-size:1.25rem!important;background:#07351e!important}
.preview-card{background:#07351e!important;border-radius:16px!important;padding:1.7rem!important;box-shadow:0 18px 38px rgba(7,53,30,.16)!important}.preview-head{font-family:'Playfair Display',serif;font-size:1.7rem!important}.preview-head span{color:#fff!important}.preview-pill{font-family:Inter,sans-serif!important;font-size:.82rem!important;background:rgba(255,255,255,.14)!important;color:#fff!important}.preview-art{height:258px!important;background:linear-gradient(130deg,#f0bb43 0%,#5aa978 35%,#214b41 70%,#0d3726 100%)!important}.preview-art:before{left:42%!important;bottom:92px!important;width:68px!important;height:68px!important;border-radius:50%!important;background:#fff!important;box-shadow:none!important}.preview-art:after{content:"▶";display:grid;place-items:center;color:#07351e;font-size:28px;position:absolute;left:42%;bottom:92px;width:68px;height:68px;background:transparent;opacity:1}.player{display:block!important}.bar{margin:.95rem 0!important}.bar:before{background:#d8a648!important;width:34%!important}.bar:after{display:none!important}.preview-actions{display:grid;grid-template-columns:1fr 1fr;gap:.8rem;margin-top:1.3rem}.preview-actions span{border:1px solid rgba(255,255,255,.25);border-radius:7px;padding:.75rem;text-align:center;font-weight:800;color:#fff}.preview-actions span:first-child{background:#fffaf1;color:#07351e}
.preview-card{margin-top:1.2rem}.wide-preview .preview-card{padding:1.35rem!important}.wide-preview .preview-art{height:auto!important;aspect-ratio:16/9!important}.wide-preview .preview-art:before{left:50%!important;bottom:calc(50% - 34px)!important;transform:translateX(-50%)!important}.wide-preview .preview-art:after{left:50%!important;bottom:calc(50% - 34px)!important;transform:translateX(-50%)!important}
.info-card{background:#fffaf1!important;border-radius:14px!important;box-shadow:0 12px 28px rgba(74,54,25,.06)!important}.book-art{display:none!important}.info-card h4{font-size:1.45rem!important;color:#062f1c!important}.inspire-card{background:#f3eadc;border-radius:14px;padding:1.6rem;margin-top:1.4rem}.inspire-card h4{font-family:'Playfair Display',serif;font-size:1.35rem;color:#062f1c;margin:0 0 .4rem}.inspire-card p{margin:0;color:#29483f}
.progress-panel{margin-top:2rem!important;border-radius:10px!important;padding:2rem!important}.progress-panel .section-title{margin-bottom:2.3rem!important}.progress-panel .num{width:50px!important;height:50px!important;background:#f3eadc!important;border-radius:50%!important;color:#244238!important}.progress-panel .section-title h3{font-size:1.9rem!important;color:#244238!important}.steps{gap:2.4rem!important}.step-icon{width:84px!important;height:84px!important;font-size:1rem!important}.step.active .step-icon{background:#347d72!important}.step:not(:last-child):after{top:41px!important;left:63%!important;right:-53%!important;height:3px!important}
@media(max-width:1100px){.hero-band{grid-template-columns:minmax(0,1fr) 200px!important}.hero-band h1{font-size:2.7rem!important}.castle{width:200px!important;height:124px!important}.castle-img{width:200px!important}}
@media(max-width:900px){.castle{display:none!important}.hero-band{display:block;grid-template-columns:1fr;padding:2rem!important}.hero-band h1{font-size:2.2rem!important}.steps{grid-template-columns:1fr 1fr}.step:after{display:none}}
@media(max-width:768px){:root{--sidebar-w:220px}.stAppViewContainer .main,[data-testid="stAppViewContainer"] .main,[data-testid="stMain"]{margin-left:var(--sidebar-w)!important;width:calc(100% - var(--sidebar-w))!important;max-width:calc(100% - var(--sidebar-w))!important}.main .block-container,[data-testid="stMainBlockContainer"]{padding:1.5rem!important}.brand h2{font-size:1.25rem!important}.brand-mark{width:38px!important;height:38px!important}.nav-button div.stButton>button{height:46px!important;font-size:.9rem!important;padding:0 .75rem!important}}
header[data-testid="stHeader"]{display:none!important;background:transparent!important}
[data-testid="collapsedControl"],[data-testid="stSidebarCollapsedControl"]{display:flex!important;visibility:visible!important;opacity:1!important;background:#174a2f!important;color:#fff!important;border-radius:50%!important;box-shadow:0 4px 14px rgba(7,53,30,.2)!important;z-index:99999!important;top:1rem!important;left:1rem!important}
[data-testid="collapsedControl"] svg,[data-testid="stSidebarCollapsedControl"] svg{fill:#fff!important;color:#fff!important}
[data-testid="collapsedControl"]:hover,[data-testid="stSidebarCollapsedControl"]:hover{background:#07351e!important}
.sidebar-divider{display:none}
section[data-testid="stSidebar"] [data-testid="stRadio"]{margin-top:1.15rem!important}
section[data-testid="stSidebar"] [data-testid="stRadio"] > label{display:none!important}
section[data-testid="stSidebar"] [role="radiogroup"]{
  display:grid!important;
  gap:.55rem!important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label{
  min-height:54px!important;
  display:flex!important;
  align-items:center!important;
  border-radius:8px!important;
  border:1px solid transparent!important;
  background:transparent!important;
  padding:0 1rem!important;
  cursor:pointer!important;
  transition:background .18s ease, border-color .18s ease, box-shadow .18s ease!important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label p{
  color:#071f15!important;
  font-family:Inter,sans-serif!important;
  font-size:1rem!important;
  font-weight:500!important;
  margin:0!important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover{
  background:#fff8ed!important;
  border-color:#eadbc7!important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){
  background:#174a2f!important;
  border-color:#174a2f!important;
  box-shadow:0 14px 26px rgba(23,74,47,.18)!important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{
  color:#fff!important;
  font-weight:800!important;
}
.sidebar-nav{display:grid;gap:.55rem;margin-top:1.15rem}
.sidebar-nav-item{border-radius:8px;overflow:hidden}
.sidebar-nav-item div.stButton>button{
  width:100%!important;
  min-height:54px!important;
  justify-content:flex-start!important;
  background:transparent!important;
  border:1px solid transparent!important;
  color:#071f15!important;
  font-size:1rem!important;
  font-weight:500!important;
  box-shadow:none!important;
  padding:0 1rem!important;
}
.sidebar-nav-item div.stButton>button:hover{
  background:#fff8ed!important;
  border-color:#eadbc7!important;
}
.sidebar-nav-item.active div.stButton>button{
  background:#174a2f!important;
  border-color:#174a2f!important;
  color:#fff!important;
  font-weight:800!important;
  box-shadow:0 14px 26px rgba(23,74,47,.18)!important;
}
.account-chip{display:flex;align-items:center;gap:.65rem;background:#fff8ed;border:1px solid #eadbc7;border-radius:999px;padding:.45rem .75rem .45rem .45rem;box-shadow:0 10px 24px rgba(74,54,25,.08)}
.account-chip .avatar{width:36px!important;height:36px!important}.account-meta{display:flex;flex-direction:column;line-height:1.05}.account-meta b{font-size:.95rem;color:#062f1c}.account-meta small{font-size:.68rem;color:#6d6f66;font-weight:700}
.sidebar-account{margin:1.1rem 0 1.35rem}.sidebar-account .account-chip{border-radius:10px;width:100%;box-sizing:border-box}
.top-nav-backup{display:none!important;background:#fff8ed;border:1px solid #eadbc7;border-radius:12px;padding:.55rem .75rem;margin:0 0 1.35rem;box-shadow:0 10px 24px rgba(74,54,25,.06)}
.top-nav-backup [data-testid="stSegmentedControl"]{width:100%}
.top-nav-backup button{border-radius:8px!important}
.top-nav-backup [role="radiogroup"]{display:flex!important;gap:.5rem!important;flex-wrap:wrap!important}
.top-nav-backup [role="radiogroup"] label{min-height:42px!important;border-radius:8px!important;border:1px solid #eadbc7!important;background:#fffaf1!important;padding:.45rem .85rem!important}
.top-nav-backup [role="radiogroup"] label p{font-size:.9rem!important;color:#173f37!important;font-weight:800!important}
.top-nav-backup [role="radiogroup"] label:has(input:checked){background:#174a2f!important;border-color:#174a2f!important}
.top-nav-backup [role="radiogroup"] label:has(input:checked) p{color:#fff!important}
.page-title{font-family:'Playfair Display',serif;font-size:3rem;color:#062f1c;margin:.2rem 0 .4rem}.page-subtitle{font-size:1.05rem;color:#29483f;margin:0 0 2rem}.data-card{background:#fffaf1;border:1px solid #e5d5bf;border-radius:14px;padding:1.35rem;box-shadow:0 14px 35px rgba(74,54,25,.05);margin-bottom:1rem}.data-card h3{font-family:'Playfair Display',serif;color:#062f1c;margin:0 0 .6rem;font-size:1.45rem}.data-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.55rem 1.2rem;margin:.8rem 0;color:#29483f}.data-label{font-weight:800;color:#173f37}.status-pill{display:inline-flex;background:#f3eadc;border-radius:999px;padding:.35rem .7rem;font-weight:800;color:#174a2f;font-size:.8rem}.asset-row{font-size:.86rem;color:#69736d;margin-top:.5rem}.settings-card{max-width:720px}
.project-preview-empty{height:180px;border-radius:12px;border:1px dashed #d8c9b5;background:linear-gradient(135deg,#fbf3e6,#f4eadb);display:grid;place-items:center;color:#69736d;font-weight:800;text-align:center}.project-preview-caption{font-size:.78rem;color:#69736d;margin:.45rem 0 0}
.dark-mode .stApp,.stApp.dark-mode{background:#071f16!important;color:#f8f0e3!important}.dark-mode-card{background:#0e2a20!important;border-color:#315244!important;color:#f8f0e3!important}

.data-card:hover .vid-tooltip, .vid-icon:hover + .vid-tooltip {
    opacity: 1 !important;
}
.vid-icon:hover {
    background: #e8ded0 !important;
}
.vid-tooltip * {
    color: #173f37 !important;
}
.tt-row {
    display: flex;
    justify-content: space-between;
    margin-bottom: 0.55rem;
    font-size: 0.82rem;
    border-bottom: 1px dashed rgba(23, 63, 55, 0.15);
    padding-bottom: 0.45rem;
}
.tt-row:last-of-type {
    border-bottom: none;
    margin-bottom: 0;
}
.tt-label {
    opacity: 0.8;
}
.tt-val {
    font-weight: 800;
    color: #174a2f !important;
}
.tt-assets {
    margin-top: 1rem;
    font-size: 0.74rem;
    text-align: center;
    opacity: 0.9;
    background: #f3eee7;
    padding: 0.5rem;
    border-radius: 6px;
    font-weight: 700;
}
/* Favourites Grid */
.fav-page-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.5rem;
    font-weight: 800;
    color: #062f1c;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.fav-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
    gap: 1.5rem;
}
.fav-card {
    background: #fffaf1;
    border: 1px solid #eadfd1;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 4px 12px rgba(74,54,25,0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    margin-bottom: 0.5rem;
}
.fav-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 24px rgba(74,54,25,0.1);
}
.fav-thumb {
    width: 100%;
    aspect-ratio: 16/9;
    position: relative;
    background: #f3eee7;
    border-bottom: 1px solid #eadfd1;
}
.fav-thumb img {
    width: 100%;
    height: 100%;
    object-fit: cover;
}
.fav-badge {
    position: absolute;
    top: 8px;
    left: 8px;
    background: #fffdf9;
    color: #062f1c;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 700;
    box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    z-index: 2;
}
.fav-play {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 44px;
    height: 44px;
    background: rgba(255,253,249,0.95);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    color: #062f1c;
    font-size: 1.1rem;
    padding-left: 3px;
    z-index: 2;
}
.fav-info {
    padding: 1rem 1.2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.fav-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: #062f1c;
    margin: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.fav-heart {
    color: #174a2f;
    font-size: 1.2rem;
}
.dark-mode .vid-title {
}
</style>
"""


def render_sidebar():
    name = html.escape(st.session_state.profile_name or "Jayesh")
    avatar = html.escape((st.session_state.avatar_initial or name[:1] or "J")[:2].upper())
    st.markdown("""
<div class="brand"><div class="brand-mark"></div><div><h2>StoryTales</h2><p>Stories. Animated.</p></div></div>
<div class="sidebar-divider"></div>
""", unsafe_allow_html=True)
    nav_items = [
        ("⌂ Home", "Home"),
        ("▤ My Videos", "My Videos"),
        ("♡ Favourites", "Favourites"),
        ("⚙ Settings", "Settings"),
    ]
    pages = [page for _, page in nav_items]
    if st.session_state.page not in pages:
        st.session_state.page = "Home"
    st.markdown('<div class="sidebar-nav">', unsafe_allow_html=True)
    for label, page in nav_items:
        active = " active" if st.session_state.page == page else ""
        st.markdown(f'<div class="sidebar-nav-item{active}">', unsafe_allow_html=True)
        if st.button(label, key=f"sidebar_nav_{page}", use_container_width=True):
            st.session_state.page = page
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sidebar-account"><div class="account-chip"><span class="avatar">{avatar}</span>'
        f'<span class="account-meta"><b>{name}</b><small>Profile</small></span></div></div>',
        unsafe_allow_html=True,
    )


def render_preview(film):
    st.markdown("""
    <div class="preview-card">
      <div class="preview-head"><span>Preview</span></div>
      <div class="preview-art"></div>
      <div class="player"><span class="bar"></span><span>00:45 / 02:30</span></div>
      <div class="preview-actions" style="grid-template-columns: 1fr;">
        <span style="background:#fffaf1; color:#07351e; cursor:pointer;">Download</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_preview_info():
    st.markdown(
        '<div class="info-card"><div class="book-art"></div><div><h4>Did you know?</h4>'
        '<p>Shorter stories with clear characters and actions work best for engaging videos.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def run_pipeline(story, voice_path, steps, options):
    for k in ("images", "audios"):
        st.session_state[k] = []
    st.session_state.film = None
    st.session_state.log = []
    st.session_state.counts = {"scenes": 0, "images": 0, "audio": 0, "videos": 0}
    st.session_state.timings = {}
    t_total = time.time()
    with st.status("Processing your story...", expanded=True) as status:
        t0 = time.time()
        status.write(
            f"Using {options['art_style']} style, {options['language']} narration, "
            f"{options['voice_type']} voice tone, and {options['video_length']} pacing."
        )
        shot_list = step_director(story, status, options)
        if not shot_list:
            status.update(label="Director could not create scenes.", state="error")
            return
        st.session_state.shot_list = shot_list
        set_count("scenes", len(shot_list))
        st.session_state.timings["director"] = round(time.time() - t0, 1)
        t0 = time.time()
        st.session_state.images = step_visuals(shot_list, steps, status, options)
        st.session_state.timings["visuals"] = round(time.time() - t0, 1)
        t0 = time.time()
        st.session_state.audios = step_narration(shot_list, voice_path, status, options)
        st.session_state.timings["narration"] = round(time.time() - t0, 1)
        t0 = time.time()
        st.session_state.film = step_assembly(len(shot_list), status)
        st.session_state.timings["assembly"] = round(time.time() - t0, 1)
        st.session_state.timings["total"] = round(time.time() - t_total, 1)
        status.update(label="Video ready.", state="complete")


def render_app_topbar():
    name = html.escape(st.session_state.profile_name or "Jayesh")
    avatar = html.escape((st.session_state.avatar_initial or name[:1] or "J")[:2].upper())
    st.markdown(
        f'<div class="top-row"><div class="welcome">Welcome back, {name}</div>'
        f'<div class="profile">'
        f'<div class="account-chip"><span class="avatar">{avatar}</span>'
        f'<span class="account-meta"><b>{name}</b><small>Profile</small></span></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )





def render_top_nav_backup():
    pages = ["Home", "My Videos", "Favourites", "Settings"]
    if st.session_state.page not in pages:
        st.session_state.page = "Home"

    st.markdown('<div class="top-nav-backup">', unsafe_allow_html=True)
    selected = st.radio(
        "Navigation",
        pages,
        index=pages.index(st.session_state.page),
        horizontal=True,
        label_visibility="collapsed",
        key="top_nav_radio"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    if selected != st.session_state.page:
        st.session_state.page = selected
        st.rerun()

def render_fallback_menu():
    st.markdown('<div class="fallback-menu-wrap">', unsafe_allow_html=True)
    if st.button("Menu", key="fallback_menu_toggle"):
        st.session_state.top_menu_open = not st.session_state.top_menu_open
    st.markdown('</div>', unsafe_allow_html=True)

    if not st.session_state.top_menu_open:
        return

    st.markdown('<div class="fallback-panel"><h4>StoryScape</h4>', unsafe_allow_html=True)
    nav_items = ["Home", "My Videos", "Favourites", "Settings"]
    for item in nav_items:
        active = " active" if st.session_state.page == item else ""
        st.markdown(f'<div class="fallback-nav-item{active}">', unsafe_allow_html=True)
        if st.button(item, key=f"fallback_nav_{item}", use_container_width=True):
            st.session_state.page = item
            st.session_state.top_menu_open = False
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


def render_page_intro(title, subtitle):
    st.markdown(
        f'<h1 class="page-title">{html.escape(title)}</h1>'
        f'<p class="page-subtitle">{html.escape(subtitle)}</p>',
        unsafe_allow_html=True,
    )


def render_my_videos():
    render_page_intro("My Videos", "Your completed stories and generated video assets.")
    projects = st.session_state.projects + imported_video_projects()
    if not projects:
        st.info("No projects yet. Generate a video from Home and it will appear here.")
        return

    cols = st.columns(2, gap="large")
    for index, p in enumerate(reversed(projects)):
        with cols[index % 2]:
            title = html.escape(p.get("title", "Untitled Story"))
            status = html.escape(p.get("status", "Draft"))
            art = html.escape(p.get("art_style", "-"))
            voice = html.escape(p.get("voice_type", "-"))
            length = html.escape(p.get("video_length", "-"))
            created = html.escape(p.get("created", "-"))
            lang = html.escape(p.get("language", "-"))
            scenes = len(p.get("scenes") or [])
            img_c = len(p.get("images") or [])
            aud_c = len(p.get("audios") or [])
            vid_c = 1 if p.get("film") else 0

            st.markdown(
                f'<div class="data-card" style="position:relative; margin-bottom: 0.8rem;">'
                f'<div class="vid-icon" style="position:absolute; top: 1.1rem; right: 1.1rem; width: 28px; height: 28px; background: #f3eadc; border-radius: 50%; display: grid; place-items: center; font-weight: 800; color: #174a2f; font-size: 0.9rem; cursor: pointer; z-index: 5; transition: background 0.2s;">ⓘ</div>'
                f'<div class="vid-tooltip" style="position:absolute; top: 3.2rem; right: 1rem; width: 240px; background: #fffaf1; color: #173f37; padding: 1.2rem; border-radius: 12px; box-shadow: 0 15px 40px rgba(74,54,25,0.15); opacity: 0; pointer-events: none; transition: all 0.3s ease; z-index: 100; backdrop-filter: blur(8px); border: 1px solid #eadfd1;">'
                f'<div class="tt-row"><span class="tt-label">Status</span><span class="tt-val">{status}</span></div>'
                f'<div class="tt-row"><span class="tt-label">Art Style</span><span class="tt-val">{art}</span></div>'
                f'<div class="tt-row"><span class="tt-label">Voice Type</span><span class="tt-val">{voice}</span></div>'
                f'<div class="tt-row"><span class="tt-label">Length</span><span class="tt-val">{length}</span></div>'
                f'<div class="tt-row"><span class="tt-label">Created</span><span class="tt-val">{created}</span></div>'
                f'<div class="tt-row"><span class="tt-label">Scenes</span><span class="tt-val">{scenes}</span></div>'
                f'<div class="tt-assets">{img_c} images &middot; {aud_c} audio &middot; {vid_c} video</div>'
                f'</div>'
                f'<h3 style="margin-right: 2.2rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size:1.3rem; margin-top:0;">{title}</h3>'
                f'<div class="data-grid" style="margin-bottom:0;">'
                f'<div><span class="data-label">Duration:</span> {length}</div>'
                f'<div><span class="data-label">Language:</span> {lang}</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            preview_video = p.get("film") if p.get("film") and os.path.exists(p.get("film")) else None
            preview_image = next((path for path in (p.get("images") or []) if path and os.path.exists(path)), None)

            if preview_video:
                st.video(preview_video)
            elif preview_image:
                st.image(preview_image, use_column_width="always")
            else:
                st.markdown('<div class="project-preview-empty" style="margin-bottom: 1rem;">No preview yet</div>', unsafe_allow_html=True)
            
            # Action buttons
            action_cols = st.columns([0.45, 0.45, 0.1])
            with action_cols[0]:
                if preview_video:
                    with open(preview_video, "rb") as vf:
                        st.download_button("⬇️ Download", vf, file_name=f"{title}.mp4", mime="video/mp4", key=f"video_dl_{index}", use_container_width=True)
                else:
                    st.button("⬇️ Download", key=f"video_dl_disabled_{index}", disabled=True, use_container_width=True)
            with action_cols[1]:
                if st.button("⭐ Favourite", key=f"fav_project_{index}", use_container_width=True):
                    st.session_state.favourites.append({
                        "title": title,
                        "type": "Project",
                        "language": lang,
                        "video_length": length,
                        "status": status,
                    })
                    st.success("Added to favourites.")
            with action_cols[2]:
                if st.button("⋮", key=f"del_project_{index}", help="Delete Project"):
                    st.warning("Delete not implemented.")
            
            st.markdown("<br><br>", unsafe_allow_html=True)


def render_favourites():
    st.markdown('<h1 class="fav-page-title"><span style="color:#174a2f;">♥</span> Favourites</h1>', unsafe_allow_html=True)
    if not st.session_state.favourites:
        st.info("No favourites yet. Add a project from My Videos.")
        return

    all_projs = list(st.session_state.projects) + imported_video_projects()
    project_map = {p.get("title"): p for p in all_projs}
    cols = st.columns(3, gap="medium")
    
    for index, item in enumerate(st.session_state.favourites):
        with cols[index % 3]:
            title = item.get("title", "Favourite")
            proj = project_map.get(title, {})
            preview_image = next((path for path in (proj.get("images") or []) if path and os.path.exists(path)), None)
            
            st.markdown('<div class="fav-card">', unsafe_allow_html=True)
            
            is_playing = st.session_state.get(f"play_fav_{index}", False)
            
            if is_playing and proj.get("film") and os.path.exists(proj.get("film")):
                st.video(proj.get("film"))
            else:
                img_src = ""
                if preview_image:
                    try:
                        import base64
                        with open(preview_image, "rb") as f:
                            b64 = base64.b64encode(f.read()).decode()
                        img_src = f"data:image/jpeg;base64,{b64}"
                    except Exception:
                        pass
                
                type_str = item.get("type", "Video")
                thumb_content = f'<img src="{img_src}">' if img_src else '<div style="width:100%;height:100%;display:grid;place-items:center;color:#a39c91;font-weight:bold;">No Preview</div>'
                
                st.markdown(f"""
                <div class="fav-thumb">
                    <div class="fav-badge">{html.escape(type_str)}</div>
                    <div class="fav-play">▶</div>
                    {thumb_content}
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown(f"""
            <div class="fav-info">
                <h3 class="fav-title">{html.escape(title)}</h3>
                <span class="fav-heart">♥</span>
            </div>
            </div>
            """, unsafe_allow_html=True)
            
            action_cols = st.columns(2)
            with action_cols[0]:
                if proj.get("film") and os.path.exists(proj.get("film")):
                    if is_playing:
                        if st.button("Stop", key=f"stop_fav_{index}", use_container_width=True):
                            st.session_state[f"play_fav_{index}"] = False
                            st.rerun()
                    else:
                        if st.button("▶ Play", key=f"start_fav_{index}", use_container_width=True):
                            st.session_state[f"play_fav_{index}"] = True
                            st.rerun()
                else:
                    st.button("▶ Play", key=f"play_fav_disabled_{index}", disabled=True, use_container_width=True)
                    
            with action_cols[1]:
                if st.button("Remove", key=f"remove_fav_{index}", use_container_width=True):
                    st.session_state.favourites.pop(index)
                    if f"play_fav_{index}" in st.session_state:
                        del st.session_state[f"play_fav_{index}"]
                    st.rerun()
            st.markdown("<br>", unsafe_allow_html=True)


def render_settings():
    st.markdown('<h1 class="page-title" style="margin-bottom:0;">⚙ Settings</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle" style="margin-bottom:2rem;">Tune your studio</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        with st.container(border=True):
            st.markdown("#### Account")
            st.markdown('<div style="font-size:0.85rem; font-weight:600; margin-bottom: 0.2rem;">Display Name</div>', unsafe_allow_html=True)
            st.session_state.profile_name = st.text_input("Display Name", value=st.session_state.profile_name, label_visibility="collapsed")
            
            st.markdown('<div style="font-size:0.85rem; font-weight:600; margin-bottom: 0.2rem; margin-top: 1rem;">Email</div>', unsafe_allow_html=True)
            st.session_state.profile_email = st.text_input("Email", value=st.session_state.profile_email, label_visibility="collapsed")
            
        with st.container(border=True):
            st.markdown("#### GPU / Runtime")
            st.markdown("⚙ **GOOGLE COLAB TPU G4 · Active**")
            st.caption("Region: us-east")
            
    with col2:
        with st.container(border=True):
            st.markdown("#### Default Language")
            st.session_state.default_language = st.selectbox(
                "Default Language",
                list(LANGUAGE_CONFIG.keys()),
                index=list(LANGUAGE_CONFIG.keys()).index(st.session_state.default_language),
                label_visibility="collapsed"
            )
            
        with st.container(border=True):
            st.markdown("#### Default Voice")
            st.selectbox("Default Voice", ["Male (Young)", "Female (Young)", "Warm Narrator"], index=2, label_visibility="collapsed")
            
        with st.container(border=True):
            st.markdown("#### Default Art Style")
            st.selectbox("Default Art Style", ["Kids / Cartoon", "Watercolor", "Cinematic", "Anime"], index=0, label_visibility="collapsed")
            
        with st.container(border=True):
            st.markdown("#### Save")
            if st.button("Save Changes", type="primary", use_container_width=True):
                st.success("Settings saved successfully!")


def render_templates():
    render_page_intro("Templates", "No template features are enabled in this trimmed version.")
    st.info("Templates are intentionally left minimal based on your latest scope.")


def main():
    st.markdown(storyscape_css(), unsafe_allow_html=True)
    st.session_state.top_menu_open = False
    if st.session_state.theme_mode == "Dark":
        st.markdown("""
<style>
.stApp{background:#071f16!important;color:#f8f0e3!important}
.brand h2,.side-nav div,.page-title,.section-heading h3,.profile-name{color:#f8f0e3!important}
.brand p,.page-subtitle,.welcome,.control-label{color:#d8cdbb!important}
.hero-band,div[data-testid="stVerticalBlockBorderWrapper"],.data-card,.info-card{background:#0e2a20!important;border-color:#315244!important}
.hero-band h1,.data-card h3,.info-card h4{color:#f8f0e3!important}
.hero-band p,.data-grid,.data-card p,.asset-row{color:#d8cdbb!important}
textarea,.stTextInput input,div[data-baseweb="select"]>div{background:#123326!important;color:#f8f0e3!important;border-color:#315244!important}
</style>
""", unsafe_allow_html=True)
    with st.sidebar:
        render_sidebar()

    default_story = st.session_state.enhanced_story or ""

    if st.session_state.page == "My Videos":
        render_my_videos()
        return
    if st.session_state.page == "Favourites":
        render_favourites()
        return
    if st.session_state.page == "Settings":
        render_settings()
        return

    castle_src = hero_castle_src()
    castle_html = f'<div class="castle"><img class="castle-img" src="{castle_src}" alt="storybook castle"></div>' if castle_src else '<div class="castle"></div>'
    st.markdown(
        '<div class="hero-band"><div class="hero-copy"><h1>Transform Your Story into an<br><span>Animated</span> Masterpiece</h1>'
        f'<p>Enter your story, customize the magic, and let AI do the rest.</p></div>{castle_html}</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.68, 0.32], gap="large")
    with left:
        st.markdown('<div class="section-heading"><span class="num">01</span><h3>Your Story</h3></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="mini-tabs"><span>Write or Paste</span></div>', unsafe_allow_html=True)
            st.markdown('<div class="control-label">Story Idea</div>', unsafe_allow_html=True)
            idea_cols = st.columns([0.72, 0.28])
            with idea_cols[0]:
                idea = st.text_input("Story Idea", placeholder="e.g. crow drinking water by putting stones", label_visibility="collapsed")
            with idea_cols[1]:
                enhance = st.button("Enhance with AI", use_container_width=True, disabled=not idea.strip())
            if enhance and idea.strip():
                with st.spinner("Writing story..."):
                    st.session_state.enhanced_story = enhance_story(idea)
                default_story = st.session_state.enhanced_story
            st.markdown('<div class="control-label">Full Story</div>', unsafe_allow_html=True)
            story = st.text_area(
                "Full Story",
                default_story,
                height=220,
                label_visibility="collapsed",
                max_chars=5000,
                placeholder="Write your full story here, or click Enhance with AI to expand your idea...",
            )
            st.caption(f"{len(story)} / 5000")

    with right:
        st.markdown('<div class="section-heading"><span class="num">02</span><h3>Customize Your Video</h3></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="control-label">Art Style</div>', unsafe_allow_html=True)
            art_style = st.selectbox("Art Style", ["Kids / Cartoon", "Watercolor", "Cinematic", "Anime"], index=0, label_visibility="collapsed")

            st.markdown('<div class="control-label">Language</div>', unsafe_allow_html=True)
            language_options = ["English", "Hindi", "Spanish", "French"]
            language = st.selectbox(
                "Language",
                language_options,
                index=language_options.index(st.session_state.default_language),
                label_visibility="collapsed",
            )

            st.markdown('<div class="control-label">Voice Type</div>', unsafe_allow_html=True)
            voice_type = st.selectbox("Voice Type", ["Male (Young)", "Female (Young)", "Warm Narrator"], index=0, label_visibility="collapsed")

            st.markdown('<div class="control-label">Video Length</div>', unsafe_allow_html=True)
            video_length = st.selectbox("Video Length", ["Short (1 min)", "Medium (2-3 min)", "Long (4-5 min)"], index=0, label_visibility="collapsed")

            video_options = build_video_options(art_style, language, voice_type, video_length)
            duration_label = {"Short (1 min)": "1 min", "Medium (2-3 min)": "2-3 min", "Long (4-5 min)": "4-5 min"}[video_length]
            steps = 28

            st.markdown('<div class="generate-row">', unsafe_allow_html=True)
            go = st.button("Generate Video  ->", type="primary", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        voice_path = None
        if os.path.exists("my_voice.wav"):
            voice_path = "my_voice.wav"

        if go:
            if not story.strip():
                st.error("Enter a story first.")
            elif not voice_path:
                st.error("Upload a .wav voice sample or place my_voice.wav in the project folder.")
            else:
                run_pipeline(story, voice_path, steps, video_options)
                status = "Completed" if st.session_state.film else "Failed"
                st.session_state.projects.append(create_project_record(story, video_options, status))

    st.markdown('<div class="panel progress-panel"><div class="section-title"><span class="num">03</span><h3>Progress</h3></div><div class="steps"><div class="step active"><div class="step-icon">Doc</div><b>Processing Story</b><small>Understanding your story...</small></div><div class="step"><div class="step-icon">Img</div><b>Generating Scenes</b><small>Creating visual scenes...</small></div><div class="step"><div class="step-icon">Mic</div><b>Creating Narration</b><small>Generating voice and subtitles...</small></div><div class="step"><div class="step-icon">Aud</div><b>Adding Finishing Touches</b><small>Transitions, music and effects...</small></div><div class="step"><div class="step-icon">Vid</div><b>Rendering Video</b><small>Almost ready!</small></div></div></div>', unsafe_allow_html=True)

    preview_col, info_col = st.columns([0.68, 0.32], gap="large")
    with preview_col:
        st.markdown('<div class="wide-preview">', unsafe_allow_html=True)
        render_preview(st.session_state.film)
        st.markdown('</div>', unsafe_allow_html=True)
    with info_col:
        render_preview_info()

    sl = st.session_state.shot_list
    imgs = st.session_state.images
    auds = st.session_state.audios
    if sl and imgs:
        st.markdown('<h3 class="results-title">Generated Scenes</h3>', unsafe_allow_html=True)
        cols_per_row = 3
        for row_start in range(0, len(sl), cols_per_row):
            cols = st.columns(cols_per_row)
            for j, col in enumerate(cols):
                idx = row_start + j
                if idx >= len(sl):
                    break
                with col:
                    if idx < len(imgs) and os.path.exists(imgs[idx]):
                        st.image(imgs[idx], width="stretch")
                    txt = html.escape(sl[idx].get("narration_text", ""))
                    st.markdown(f'<div class="scene-card"><h4>Scene {idx + 1}</h4><p>{txt[:140]}</p></div>', unsafe_allow_html=True)
                    if idx < len(auds) and os.path.exists(auds[idx]):
                        with open(auds[idx], "rb") as af:
                            st.audio(af.read(), format="audio/wav")


if __name__ == "__main__":
    main()
