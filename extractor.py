
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


def get_llm():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing from your .env file.")

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        max_retries=2
    )


def extract_action_items(transcript):
    if not transcript or not transcript.strip():
        return "No transcript available to extract action items."

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """Analyze the following video transcript and extract
        the important action items, tasks, or practical steps.

        If there are no explicit tasks, list the key things
        a learner should remember.

        Return the result as clear bullet points.
        Do not invent information that is absent from the transcript.

        Transcript:
        {transcript}
        """
    )

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({"transcript": transcript})

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


def get_llm():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing from your .env file.")

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        max_retries=2
    )


def run_extraction(transcript, instruction):
    if not transcript or not transcript.strip():
        return "No transcript available."

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """Analyze the video transcript and follow these instructions.

        {instruction}

        Use only information supported by the transcript.
        Do not invent details.

        Transcript:
        {transcript}
        """
    )

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "instruction": instruction,
        "transcript": transcript
    })


def extract_action_items(transcript):
    return run_extraction(
        transcript,
        "Extract practical action items, tasks, and steps as bullet points. "
        "If none are explicitly stated, list useful practical takeaways."
    )


def extract_key_decisions(transcript):
    return run_extraction(
        transcript,
        "Extract the key decisions, conclusions, or important judgments "
        "mentioned in the transcript as bullet points. If none are found, "
        "say that no explicit decisions were identified."
    )


def extract_questions(transcript):
    return run_extraction(
        transcript,
        "Identify the questions asked in the transcript. Preserve their "
        "meaning and list them as bullet points. If no questions are found, "
        "say that no questions were identified."
    )
