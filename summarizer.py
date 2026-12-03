
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def get_llm():
    """Connect to the Groq-hosted language model."""

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        max_retries=2
    )


def split_transcript(transcript):
    """Split a long transcript into smaller chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)


def summarize(transcript):
    """Summarize the transcript using Groq."""

    if not transcript or not transcript.strip():
        raise ValueError("Transcript is empty.")

    llm = get_llm()
    chunks = split_transcript(transcript)

    chunk_prompt = ChatPromptTemplate.from_template(
        """Summarize the following video transcript.

        Keep the important information, main ideas, facts,
        and explanations. Use simple, clear language.

        Transcript:
        {text}
        """
    )

    chunk_chain = chunk_prompt | llm | StrOutputParser()
    summaries = []

    for index, chunk in enumerate(chunks, start=1):
        print(f"Summarizing chunk {index}/{len(chunks)}...")

        try:
            result = chunk_chain.invoke({"text": chunk})
            summaries.append(result)

        except Exception as error:
            raise RuntimeError(
                f"Groq summarization failed on chunk {index}: "
                f"{error}"
            ) from error

    combined_text = "\n\n".join(summaries)

    final_prompt = ChatPromptTemplate.from_template(
        """Create a clear, well-organized final summary
        of the following video content.

        Include:
        1. Main topic
        2. Important points
        3. Key facts or explanations
        4. Final takeaway

        Use simple language and avoid repetition.

        Content:
        {text}
        """
    )

    final_chain = final_prompt | llm | StrOutputParser()

    try:
        return final_chain.invoke({"text": combined_text})

    except Exception as error:
        print(f"Final combination failed: {error}")
        return combined_text


def generate_title(transcript):
    """Generate a short title for the video."""

    if not transcript or not transcript.strip():
        return "Untitled Video"

    try:
        llm = get_llm()

        prompt = ChatPromptTemplate.from_template(
            """Generate one concise, meaningful title
            for a video based on this transcript.

            Return only the title, without quotation marks.

            Transcript:
            {text}
            """
        )

        chain = prompt | llm | StrOutputParser()

        title = chain.invoke({
            "text": transcript[:12000]
        })

        return title.strip().strip('"')

    except Exception as error:
        print(f"Title generation failed: {error}")
        return "Untitled Video"
