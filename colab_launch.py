"""
StoryTales — Colab Launcher
============================
Run this script inside a Google Colab cell to launch the StoryTales UI.

Usage (in a Colab notebook):
    Step 1:  Upload the project folder to Colab or clone the repo.
    Step 2:  Run this script in a cell:

        %cd /content/StoryTales-main
        !python colab_launch.py

    The script installs all dependencies, starts Streamlit,
    and opens a public tunnel so you can access the app in your browser.
"""

import subprocess
import sys
import os
import time

REQUIREMENTS = [
    "streamlit",
    "diffusers",
    "transformers",
    "accelerate",
    "TTS",
    "pyngrok",
    "Pillow",
    "ollama",
    "ffmpeg-python",
    "opencv-python",
]

# ── 1. Install packages ─────────────────────────────────────────────────────

print("━" * 50)
print("  🎬  StoryTales — Setting up environment")
print("━" * 50)

for pkg in REQUIREMENTS:
    print(f"  📦  {pkg} …", end="", flush=True)
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", pkg],
        capture_output=True, text=True,
    )
    print("  ✓" if r.returncode == 0 else f"  ✗ ({r.stderr.strip()[:60]})")

# ── 2. Ensure FFmpeg is available ────────────────────────────────────────────

ffmpeg_check = subprocess.run(["which", "ffmpeg"], capture_output=True)
if ffmpeg_check.returncode != 0:
    print("  📦  Installing FFmpeg …", end="", flush=True)
    subprocess.run(["apt-get", "-qq", "install", "-y", "ffmpeg"], capture_output=True)
    print("  ✓")
else:
    print("  ✓  FFmpeg found")

# ── 3. Ensure project_assets dir exists ──────────────────────────────────────

os.makedirs("project_assets", exist_ok=True)

# ── 4. Kill any old Streamlit process ────────────────────────────────────────

subprocess.run("kill -9 $(pgrep -f streamlit) 2>/dev/null", shell=True, capture_output=True)

# ── 5. Start Streamlit ──────────────────────────────────────────────────────

print("\n🚀  Starting Streamlit …")
proc = subprocess.Popen(
    [
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.port", "8501",
        "--server.headless", "true",
        "--server.fileWatcherType", "none",
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
time.sleep(6)

if proc.poll() is not None:
    print("❌  Streamlit failed to start.")
    print(proc.stderr.read().decode()[:500])
    sys.exit(1)

# ── 6. Open tunnel ──────────────────────────────────────────────────────────

print("🌐  Opening public tunnel …\n")

url = None
try:
    from pyngrok import ngrok

    token = os.environ.get("NGROK_AUTH_TOKEN", "3CAxAWp0QLRyCJwNtmzw3Y6GIkT_7bsAHVMF9e3tpGiCtH7XF")
    ngrok.set_auth_token(token)

    tunnel = ngrok.connect(8501, "http")
    url = tunnel.public_url
except Exception as e:
    print(f"  ⚠  pyngrok tunnel failed: {e}")
    print("     Trying localtunnel as fallback …\n")
    try:
        # Install localtunnel if npm is available
        subprocess.run(["npm", "install", "-g", "localtunnel"], capture_output=True)
        lt_proc = subprocess.Popen(
            ["lt", "--port", "8501"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        time.sleep(4)
        line = lt_proc.stdout.readline()
        if "url" in line.lower() or "https" in line.lower():
            url = line.strip().split()[-1]
    except Exception:
        pass

# ── Done ─────────────────────────────────────────────────────────────────────

print("━" * 50)
if url:
    print(f"  🎬  StoryTales is live!")
    print(f"  🔗  {url}")
else:
    print(f"  🎬  StoryTales running on localhost:8501")
    print(f"     (set NGROK_AUTH_TOKEN env var for a public URL)")
print("━" * 50)

# Keep the process alive so Colab doesn't kill it
try:
    proc.wait()
except KeyboardInterrupt:
    proc.kill()
    print("\n👋  StoryTales stopped.")
