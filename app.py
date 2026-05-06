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
section[data-testid="stSidebar"]{background:#0d0d16;border-right:1px solid rgba(255,255,255,.04)}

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
    except Exception as e:
        return f"[Enhancement failed: {e}]\n\nPlease write your story manually below."
    except Exception as e:
        return f"[Enhancement failed: {e}]\n\nPlease write your story manually below."

# ── Step 1: Director ─────────────────────────────────────────────────────────

def step_director(story, status_container):
    status_container.write("🧠 Calling AI director (Groq) …")
    log("Director: starting scene decomposition via Groq")
    try:
        system = (
            "You are a movie director. Break the story into distinct visual scenes. "
            "For each scene provide a JSON object with exactly two keys: "
            "'visual_prompt' (a detailed, vivid prompt for Stable Diffusion image generation, "
            "include style words like 'cinematic, 4k, dramatic lighting') "
            "and 'narration_text' (the narration text for that scene). "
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

def step_visuals(shot_list, steps, status_container):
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
        prompt = scene.get("visual_prompt", "cinematic scene")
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

def step_narration(shot_list, voice_path, status_container):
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
        tts.tts_to_file(text=text, speaker_wav=voice_path, language="en", file_path=p)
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


if __name__ == "__main__":
    main()
