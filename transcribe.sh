#!/bin/bash
# transcribe.sh - Extract a speaker-diarized transcript from an audio/video file
# Usage: ./transcribe.sh <audio_file> [num_speakers] [--no-diarize]
#
# Examples:
#   ./transcribe.sh meeting.m4a              # Auto-detect speakers
#   ./transcribe.sh meeting.mp4 2            # Specify 2 speakers
#   ./transcribe.sh podcast.wav 3            # Specify 3 speakers
#   ./transcribe.sh lecture.m4a --no-diarize # Transcript only, no speaker labels

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Load .env.local if present
if [ -f "$SCRIPT_DIR/.env.local" ]; then
    export $(grep -v '^#' "$SCRIPT_DIR/.env.local" | xargs)
fi

VENV_DIR="${WHISPERX_VENV:-$HOME/.whisperx-venv}"
HF_TOKEN="${HF_TOKEN:-}"

# Parse arguments
AUDIO_FILE="$1"
NUM_SPEAKERS=""
DIARIZE=true

if [ -z "$AUDIO_FILE" ]; then
    echo "Usage: ./transcribe.sh <audio_file> [num_speakers] [--no-diarize]"
    echo ""
    echo "Options:"
    echo "  num_speakers   Number of speakers (auto-detected if omitted)"
    echo "  --no-diarize   Skip speaker identification"
    echo ""
    echo "Environment variables:"
    echo "  HF_TOKEN       HuggingFace token (required for diarization)"
    exit 1
fi

if [ ! -f "$AUDIO_FILE" ]; then
    echo "Error: File not found: $AUDIO_FILE"
    exit 1
fi

shift
for arg in "$@"; do
    case "$arg" in
        --no-diarize) DIARIZE=false ;;
        [0-9]*) NUM_SPEAKERS="$arg" ;;
    esac
done

# Derive output filenames from input
BASENAME="$(basename "$AUDIO_FILE" | sed 's/\.[^.]*$//')"
OUTPUT_DIR="$(cd "$(dirname "$AUDIO_FILE")" && pwd)"
OUTPUT_TXT="$OUTPUT_DIR/${BASENAME}_transcript.txt"
OUTPUT_JSON="$OUTPUT_DIR/${BASENAME}_transcript.json"

# Check HF token for diarization
if [ "$DIARIZE" = "true" ] && [ -z "$HF_TOKEN" ]; then
    echo "Error: HF_TOKEN environment variable required for speaker diarization."
    echo "Get a free token at https://huggingface.co/settings/tokens"
    echo "Or run with --no-diarize to skip speaker identification."
    exit 1
fi

# Check venv exists
if [ ! -d "$VENV_DIR" ]; then
    echo "Error: Python venv not found at $VENV_DIR"
    echo "Set up with: python3.13 -m venv $VENV_DIR && source $VENV_DIR/bin/activate && pip install whisperx pyannote.audio"
    exit 1
fi

AUDIO_FULL="$(cd "$(dirname "$AUDIO_FILE")" && pwd)/$(basename "$AUDIO_FILE")"

echo "Transcribing: $AUDIO_FILE"
echo "Output:       $OUTPUT_TXT"
echo "Diarize:      $DIARIZE"
[ -n "$NUM_SPEAKERS" ] && echo "Speakers:     $NUM_SPEAKERS"
echo ""

source "$VENV_DIR/bin/activate"

python3 << PYEOF
import whisperx
import json
import sys
import os

device = "cpu"
audio_file = "$AUDIO_FULL"
diarize = $( [ "$DIARIZE" = "true" ] && echo "True" || echo "False" )
num_speakers = $( [ -n "$NUM_SPEAKERS" ] && echo "$NUM_SPEAKERS" || echo "None" )
hf_token = "$HF_TOKEN"
output_txt = "$OUTPUT_TXT"
output_json = "$OUTPUT_JSON"

# Step 1: Transcribe
print("Step 1/3: Transcribing with Whisper large-v3...")
model = whisperx.load_model("large-v3", device, compute_type="int8", language="en")
result = model.transcribe(audio_file, batch_size=4, language="en")
print(f"  {len(result['segments'])} segments found")

# Step 2: Align
print("Step 2/3: Aligning timestamps...")
model_a, metadata = whisperx.load_align_model(language_code="en", device=device)
result = whisperx.align(result["segments"], model_a, metadata, audio_file, device, return_char_alignments=False)
print(f"  {len(result['segments'])} segments aligned")

# Step 3: Diarize (optional)
if diarize:
    print("Step 3/3: Identifying speakers...")
    from whisperx.diarize import DiarizationPipeline
    diarize_model = DiarizationPipeline(token=hf_token, device=device)
    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers
    diarize_segments = diarize_model(audio_file, **kwargs)
    result = whisperx.assign_word_speakers(diarize_segments, result)
    print("  Done!")
else:
    print("Step 3/3: Skipping diarization")

# Save JSON
with open(output_json, "w") as f:
    json.dump(result["segments"], f, indent=2, default=str)

# Save readable transcript
with open(output_txt, "w") as f:
    if diarize:
        current_speaker = None
        for seg in result["segments"]:
            start = seg["start"]
            speaker = seg.get("speaker", "UNKNOWN")
            text = seg["text"].strip()
            if speaker != current_speaker:
                f.write(f"\n[{int(start//60):02d}:{int(start%60):02d}] {speaker}:\n")
                current_speaker = speaker
            f.write(f"  {text}\n")
    else:
        for seg in result["segments"]:
            start = seg["start"]
            end = seg["end"]
            text = seg["text"].strip()
            f.write(f"[{int(start//60):02d}:{int(start%60):02d} - {int(end//60):02d}:{int(end%60):02d}] {text}\n")

print(f"\nTranscript saved to: {output_txt}")
print(f"JSON saved to:       {output_json}")
PYEOF
