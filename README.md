# TrailerGenie.AI

A Python-powered tool that automatically generates engaging movie trailers from full-length videos. Using AI-driven scene detection, emotional analysis, and smart selection, it crafts dynamic trailers with visual effects like zooms, slides, speed ramps, and color grading—all in under 15-30 minutes on standard hardware depending on movie length.

## 🚀 Quick Start

Transform your video into a trailer with a single command:

```bash
pip install -r requirements.txt
python trailer_genie.py --input_video your_movie.mp4 --target_duration 120 --output trailer.mp4
```

Watch as it detects scenes, analyzes emotions, selects highlights, and assembles a polished trailer!

## 📖 Features

- **Intelligent Scene Detection**: Uses PySceneDetect to identify cuts and transitions, with fallback for robust handling.
- **AI-Powered Analysis**: Transcribes speech with Whisper and detects emotions via DistilBERT for scoring trailer potential.
- **Narrative-Driven Selection**: Balances scenes across story arcs (setup, action, climax) for coherent flow.
- **Dynamic Effects**: Applies category-specific enhancements:
  - Action: Speed boosts, color pops, high contrast.
  - Climax: Slow-motion drama, black-and-white flair.
  - Position-based: Zooms, slides, mirrors for cinematic variety.
- **Fast & Efficient**: Processes 2-hour videos in ~2-3 minutes; exports at 720p/24fps.
- **CLI Simplicity**: Easy flags for duration, output, and more—no GUI needed.

## 🛠️ Installation

1. **Clone or Download**: Get the code from this repo.
2. **Virtual Environment** (Recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

   **Key Libraries**:

   - `moviepy`: Video editing core.
   - `scenedetect`: Scene boundary detection.
   - `openai-whisper`: Speech-to-text.
   - `transformers`: Emotion analysis (Hugging Face).
   - `opencv-python`: Custom effects.
   - `numpy`: Numerical ops.
   - `ffmpeg`: Audio extraction (system install required: [ffmpeg.org](https://ffmpeg.org)).

   **Note**: FFmpeg must be installed and in your PATH for audio handling.

4. **Optional**: For GPU acceleration (Whisper/Transformers), install with CUDA support.

## 📋 Requirements

See `requirements.txt` for full list. Core versions:

- Python 3.8+
- moviepy >= 1.0.3
- scenedetect[opencv] >= 0.6.3
- openai-whisper >= 20231117
- transformers >= 4.35.0
- opencv-python >= 4.8.0
- numpy >= 1.24.0

## ⚙️ Usage

### Command-Line Interface

```bash
python trailer_genie.py --help
```

**Basic Usage**:

```bash
python trailer_genie.py --input_video path/to/video.mp4 --target_duration 120 --output my_trailer.mp4
```

**Options**:

- `--input_video` (required): Path to source video (MP4 recommended).
- `--target_duration` (default: 120): Trailer length in seconds.
- `--output` (default: `enhanced_trailer.mp4`): Output file path.

**Example**:

```bash
# Generate a 90-second action-packed trailer
python trailer_genie.py --input_video action_movie.mp4 --target_duration 90 --output epic_trailer.mp4
```

### Pipeline Workflow

The tool runs a 4-step automated pipeline:

1. **Scene Detection**: Identifies and categorizes scenes (e.g., setup, climax).
2. **Scene Analysis**: Scores scenes via speech transcription and emotion detection.
3. **Smart Selection**: Picks a balanced mix for your target length.
4. **Dynamic Assembly**: Edits with effects, fades, and audio polish.

Monitor progress via console logs. Output: A ready-to-share MP4 trailer!

## 🔍 Example Output

For a 2-hour sci-fi film:

- **Input**: `sci_fi_epic.mp4` (7200s)
- **Detected**: 45 scenes
- **Selected**: 15 scenes (total ~125s)
- **Effects Applied**: Zoom-ins for setups, speed-ups for chases, B&W for climaxes
- **Result**: `enhanced_trailer.mp4` – Tense, teaser-style promo!
