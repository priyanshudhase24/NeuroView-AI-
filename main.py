
import os
import json
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

from langchain_groq import ChatGroq

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import build_rag_chain, ask_question
from core.text_to_speech import speak_text


def convert_to_hindi(text):
    """Convert English/Hinglish into Hindi Devanagari."""

    if not text or not str(text).strip():
        raise ValueError("Cannot convert empty text into Hindi.")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from your .env file.")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        api_key=api_key,
    )

    # Translate the text in smaller pieces
    parts = [
        text[i:i + 2500]
        for i in range(0, len(text), 2500)
    ]

    translated_parts = []

    for i, part in enumerate(parts, start=1):
        print(f"Translating Hindi part {i}/{len(parts)}...")

        prompt = f"""
Convert the following content into natural Hindi written in
Devanagari script.

Rules:
1. Translate English sentences into Hindi.
2. Convert Romanized Hindi/Hinglish into Devanagari.
3. Preserve the meaning and all important details.
4. Keep technical terms, abbreviations, numbers and standards accurate.
5. Do not summarize or omit information.
6. Return only the converted content.

Content:
{part}
"""

        response = llm.invoke(prompt)
        result = response.content

        # Handle string and block-based response formats
        if isinstance(result, list):
            result = " ".join(
                item.get("text", "")
                for item in result
                if isinstance(item, dict)
            )

        result = str(result or "").strip()

        if not result:
            raise ValueError(
                f"Groq returned an empty Hindi translation for part {i}. "
                "Check your Groq model/API response."
            )

        translated_parts.append(result)

    translated_text = "\n".join(translated_parts)

    if not translated_text.strip():
        raise ValueError("Hindi conversion produced empty text.")

    return translated_text


def run_pipeline(source: str, language: str = "english") -> dict:
    print("Starting AI Video Assistant...")

    chunks = process_input(source)

    print("Starting transcription...")
    transcript = transcribe_all(chunks, language)

    print("Transcript length:", len(transcript) if transcript else 0)

    if not transcript or not str(transcript).strip():
        raise ValueError(
            "Transcription returned empty text. "
            "Check core/transcriber.py."
        )

    transcript = str(transcript).strip()

    # Convert transcript into Hindi
    if language == "hinglish":
        print("Converting transcript into Hindi...")
        transcript = convert_to_hindi(transcript)

    if not transcript.strip():
        raise ValueError("Transcript became empty after Hindi conversion.")

    print(f"\nTranscript (first 300 characters):\n{transcript[:300]}")

    # Generate title, summary and key information
    print("\nGenerating title, summary and key information...")

    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)

    # Convert generated results into Hindi
    if language == "hinglish":
        print("Converting results into Hindi...")

        title = convert_to_hindi(str(title))
        summary = convert_to_hindi(str(summary))

        action_items = convert_to_hindi(
            json.dumps(action_items, ensure_ascii=False)
        )
        decisions = convert_to_hindi(
            json.dumps(decisions, ensure_ascii=False)
        )
        questions = convert_to_hindi(
            json.dumps(questions, ensure_ascii=False)
        )

    # Build question-answer system
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    source = input("Enter YouTube URL or local file path: ").strip()

    language = (
        input("Language (english/hinglish): ").strip().lower()
        or "english"
    )

    if language not in ("english", "hinglish"):
        print("Invalid language. Choose english or hinglish.")
        raise SystemExit(1)

    try:
        result = run_pipeline(source, language)

        print("\n" + "=" * 60)
        print(f"📌 Title: {result['title']}")
        print(f"\n📋 Summary:\n{result['summary']}")
        print(f"\n✅ Action Items:\n{result['action_items']}")
        print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
        print(f"\n❓ Open Questions:\n{result['open_questions']}")
        print("=" * 60)

        print("\n🔊 Speaking the summary...")
        speak_text(str(result["summary"]))

        print("\n💬 Chat with your video (type 'exit' to quit)\n")
        rag_chain = result["rag_chain"]

        while True:
            question = input("You: ").strip()

            if question.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break

            if not question:
                continue

            try:
                answer = ask_question(rag_chain, question)

                if language == "hinglish":
                    answer = convert_to_hindi(str(answer))

                print(f"\n🤖 Assistant: {answer}\n")

                speak = input("Speak this answer? (y/n): ").strip().lower()

                if speak == "y":
                    speak_text(str(answer))

            except Exception as e:
                print(f"Error while answering your question: {e}")

    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")

    except Exception as e:
        print(f"\nAn error occurred: {e}")
