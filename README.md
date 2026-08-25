# StoryTales

# StoryTales 🎬📖

**StoryTales** is an AI-powered story-to-film pipeline built with **Streamlit**. It transforms a simple story idea into a narrated visual story by combining AI story enhancement, scene generation, voice synthesis, and video assembly.

## ✨ Features

* 📝 Story idea input and story editor
* 🤖 AI-powered story enhancement using Groq
* 🎨 Multiple art styles:

  * Kids / Cartoon
  * Watercolor
  * Cinematic
  * Anime
* 🌍 Multiple languages:

  * English
  * Hindi
  * Spanish
  * French
* 🎙️ Multiple voice types:

  * Male (Young)
  * Female (Young)
  * Warm Narrator
* 🖼️ AI-generated scene images using SDXL
* 🔊 AI narration using XTTS
* 🎞️ Video generation and assembly using FFmpeg
* 📊 Generation progress tracking
* 🖼️ Generated scenes gallery
* 🔊 Scene-by-scene audio playback
* 🎬 Final video preview
* ⬇️ Final video download

## 🏗️ Pipeline

```text
Story Idea
    ↓
AI Story Enhancement (Groq)
    ↓
Scene / Shot List Generation
    ↓
AI Scene Image Generation (SDXL)
    ↓
Scene Narration Generation (XTTS)
    ↓
Video Generation / Assembly
    ↓
FFmpeg
    ↓
Final Story Film
```

## 🛠️ Technology Stack

| Component         | Technology |
| ----------------- | ---------- |
| UI                | Streamlit  |
| Story Enhancement | Groq       |
| Image Generation  | SDXL       |
| Voice Generation  | XTTS       |
| Video Processing  | FFmpeg     |
| Language          | Python     |

---

# 🚀 Run Locally

## 1. Clone or download the project

Open PowerShell and navigate to the project directory:

```powershell
cd D:\projects\StoryTales-main
```

## 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## 3. Start Streamlit

```powershell
python -m streamlit run app.py
```

## 4. Open the application

Open your browser and go to:

```text
http://localhost:8501
```

---

# 📁 Project Structure

```text
StoryTales-main/
│
├── app.py
├── main.py
├── director.py
├── narrator.py
├── final_editor.py
├── master_shot_list.json
├── requirements.txt
├── my_voice.wav
│
├── project_assets/
│   ├── scene_01_audio.wav
│   ├── scene_02_audio.wav
│   ├── ...
│   └── generated images/videos
│
└── README.md
```

---

# 🎨 Generation Workflow

### 1. Enter Story

Provide a story idea or write/edit the complete story using the StoryTales editor.

### 2. Enhance Story

The story can be enhanced using the Groq-powered `enhance_story()` functionality.

### 3. Generate Scenes

The story is converted into individual scenes containing:

* Scene description
* Visual prompt
* Narration
* Scene metadata

### 4. Generate Images

SDXL generates an image for each scene.

Expected output:

```text
scene_01.png
scene_02.png
scene_03.png
...
```

Generated images should appear in the UI immediately after each scene is completed.

### 5. Generate Narration

Each scene receives generated narration using XTTS.

Expected output:

```text
scene_01_audio.wav
scene_02_audio.wav
scene_03_audio.wav
...
```

The generated audio should be playable directly from the Streamlit interface.

### 6. Generate Video

The generated scene assets are processed and assembled into the final video using FFmpeg.

The final video is displayed in the Streamlit interface and can be downloaded.

---

# 📊 Progress Tracking

StoryTales provides progress feedback while the pipeline is running.

Example:

```text
✓ Story Enhanced

✓ Scene List Generated

✓ Scene 1 Image Generated
✓ Scene 1 Narration Generated

✓ Scene 2 Image Generated
⏳ Scene 2 Narration Generating...

⏳ Generating Final Video...

✓ Video Generated Successfully
```

The interface should update progressively rather than waiting until the entire pipeline finishes.

---

# 💾 Generated Assets

Generated assets are stored inside the project assets directory.

Example:

```text
project_assets/
│
├── scene_01.png
├── scene_01_audio.wav
│
├── scene_02.png
├── scene_02_audio.wav
│
├── scene_03.png
├── scene_03_audio.wav
│
└── final_video.mp4
```

---

# 🧠 Resource Management

For GPU-based environments such as Google Colab, StoryTales should avoid keeping multiple large AI models loaded simultaneously.

The recommended workflow is:

```text
Load SDXL
   ↓
Generate images
   ↓
Release SDXL
   ↓
Load XTTS
   ↓
Generate narration
   ↓
Release XTTS
   ↓
Generate / assemble video
   ↓
Release video model
```

This helps reduce GPU memory usage and prevents CUDA out-of-memory errors.

---

# ⚠️ Troubleshooting

### Streamlit does not start

Try:

```powershell
python -m streamlit run app.py
```

instead of:

```powershell
streamlit run app.py
```

### Port 8501 is already in use

Run Streamlit on another port:

```powershell
python -m streamlit run app.py --server.port 8502
```

Then open:

```text
http://localhost:8502
```

### Generated images are not visible

Check whether the images actually exist:

```python
import os

print(os.listdir("project_assets"))
```

Look for:

```text
scene_01.png
scene_02.png
scene_03.png
```

If the files exist but are not visible in Streamlit, the issue is likely in the UI display logic.

### CUDA Out of Memory

Reduce image resolution and inference settings and ensure unused models are released from memory:

```python
import gc
import torch

gc.collect()
torch.cuda.empty_cache()
```

---

# 🎯 Project Goal

StoryTales aims to provide an end-to-end AI story-to-film experience where users can:

**Create → Enhance → Visualize → Narrate → Generate → Watch**

their own AI-powered stories.
