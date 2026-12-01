import io
from gtts import gTTS

SUPPORTED_TTS_LANGUAGES = {"kn", "hi", "ta", "te"}


def generate_audio_mp3(text: str, language_code: str) -> bytes:
    """
    Generate MP3 audio bytes using gTTS for the given text in the selected regional language.
    Supported language codes: kn, hi, ta, te.
    """
    if language_code not in SUPPORTED_TTS_LANGUAGES:
        raise ValueError(f"Unsupported TTS language: {language_code}")

    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("No text provided for audio generation.")

    tts = gTTS(text=clean_text, lang=language_code, slow=False)
    mp3_buffer = io.BytesIO()
    tts.write_to_fp(mp3_buffer)
    mp3_buffer.seek(0)
    return mp3_buffer.read()
