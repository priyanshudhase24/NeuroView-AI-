
import pyttsx3


def speak_text(text: str):
    """Convert text into speech and play it aloud."""

    if not text or not text.strip():
        print("No text available to speak.")
        return

    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        engine.setProperty("volume", 1.0)

        engine.say(text)
        engine.runAndWait()
        engine.stop()

    except Exception as e:
        print(f"Text-to-speech error: {e}")
