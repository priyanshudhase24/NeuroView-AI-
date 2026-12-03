
import os
import requests
import whisper
from dotenv import load_dotenv
from pydub import AudioSegment

load_dotenv()

SARVAM_PIECE_SECONDS = 25
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

_model = None


def load_model():
    global _model

    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")

    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    model = load_model()
    result = model.transcribe(chunk_path, task="transcribe")
    return result.get("text", "").strip()


def _send_to_sarvam(piece_path: str, translate_to_english=True) -> str:
    """Send an audio piece to Sarvam and extract its transcription."""

    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is missing. Check your .env file.")

    url = SARVAM_TRANSLATE_URL if translate_to_english else SARVAM_STT_URL

    headers = {"api-subscription-key": api_key}

    with open(piece_path, "rb") as audio_file:
        files = {
            "file": (
                os.path.basename(piece_path),
                audio_file,
                "audio/wav",
            )
        }
        data = {"model": SARVAM_MODEL}

        response = requests.post(
            url,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        raise RuntimeError(
            f"Sarvam API error {response.status_code}: {response.text}"
        )

    result = response.json()
    print("Sarvam response fields:", list(result.keys()))

    # Different API responses may use different text field names.
    text = (
        result.get("transcript")
        or result.get("transcription")
        or result.get("text")
        or ""
    )

    if not isinstance(text, str):
        text = ""

    return text.strip()


def transcribe_chunk_sarvam(
    chunk_path: str,
    translate_to_english=True,
) -> str:
    """Split audio into pieces and transcribe each piece."""

    audio = AudioSegment.from_file(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    full_text = []

    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start:start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  → Sarvam piece {i + 1}/{total_pieces} ...")
            text = _send_to_sarvam(
                piece_path,
                translate_to_english=translate_to_english,
            )

            if text:
                full_text.append(text)
            else:
                print(f"Warning: No text returned for piece {i + 1}.")

        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return " ".join(full_text).strip()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    language = language.lower().strip()

    if language == "hinglish":
        # Translate the spoken content to English, then convert it
        # to Hindi in main.py using the language model.
        return transcribe_chunk_sarvam(
            chunk_path,
            translate_to_english=True,
        )

    return transcribe_chunk_whisper(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    full_transcript = []

    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(chunk, language=language)

        if text:
            full_transcript.append(text)

    transcript = " ".join(full_transcript).strip()
    print("Transcription complete.")
    print("Total transcript characters:", len(transcript))

    if not transcript:
        raise RuntimeError(
            "Transcription returned empty text. "
            "Check the Sarvam response fields printed above."
        )

    return transcript
