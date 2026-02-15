# Transcriber

A simple local audio/video transcription tool with speaker diarization. Runs entirely on your machine using [WhisperX](https://github.com/m-bain/whisperX) and [pyannote](https://github.com/pyannote/pyannote-audio).

## Setup

Requires Python 3.13, ffmpeg, and a [HuggingFace](https://huggingface.co) account (free).

```bash
# Install ffmpeg
brew install ffmpeg

# Create Python venv and install dependencies
python3.13 -m venv ~/.whisperx-venv
source ~/.whisperx-venv/bin/activate
pip install whisperx pyannote.audio

# Accept gated model terms (required for speaker diarization)
# Visit each link and click "Agree":
#   https://huggingface.co/pyannote/segmentation-3.0
#   https://huggingface.co/pyannote/speaker-diarization-3.1
#   https://huggingface.co/pyannote/speaker-diarization-community-1

# Set your HuggingFace token
export HF_TOKEN="hf_your_token_here"
```

## Usage

```bash
# Transcribe with auto-detected speakers
./transcribe.sh meeting.m4a

# Specify number of speakers
./transcribe.sh meeting.m4a 2

# Transcript only, no speaker labels
./transcribe.sh lecture.m4a --no-diarize

# Works with video files too
./transcribe.sh recording.mp4 3
```

## Output

For an input file `meeting.m4a`, the script produces:

- `meeting_transcript.txt` — timestamped, speaker-labeled transcript
- `meeting_transcript.json` — full JSON with word-level data

## How it works

1. **Transcription** — Whisper large-v3 via [CTranslate2](https://github.com/OpenNMT/CTranslate2) (int8 quantized, runs on CPU)
2. **Alignment** — wav2vec2 forced alignment for accurate word timestamps
3. **Diarization** — pyannote speaker embedding + clustering to identify who said what
