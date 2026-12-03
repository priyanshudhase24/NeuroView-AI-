
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from main import run_pipeline
from core.rag_engine import ask_question
from core.text_to_speech import speak_text

load_dotenv()

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NeuroView AI | Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# CUSTOM CSS: DARK THEME + ANIMATIONS
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #080b16;
        --panel: #111629;
        --border: rgba(148,163,184,0.16);
        --text: #f1f5f9;
        --muted: #94a3b8;
        --purple: #a78bfa;
        --blue: #60a5fa;
        --cyan: #67e8f9;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 0% 0%, rgba(91,33,182,0.18), transparent 38%),
            radial-gradient(ellipse at 100% 10%, rgba(14,165,233,0.12), transparent 35%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8,11,22,0.75);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101429 0%, #090c18 100%);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(18px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes glow {
        0%, 100% { box-shadow: 0 0 12px rgba(139,92,246,0.12); }
        50% { box-shadow: 0 0 28px rgba(139,92,246,0.28); }
    }

    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-4px); }
    }

    .hero {
        padding: 30px;
        border-radius: 24px;
        border: 1px solid rgba(167,139,250,0.27);
        background:
            linear-gradient(115deg, rgba(91,33,182,0.24), rgba(15,23,42,0.92) 55%, rgba(8,145,178,0.13));
        animation: fadeUp 0.65s ease-out, glow 5s ease-in-out infinite;
        margin-bottom: 24px;
    }

    .hero-title {
        font-size: clamp(28px, 4vw, 45px);
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -1.6px;
        margin: 10px 0;
        color: #ffffff;
    }

    .gradient-text {
        background: linear-gradient(90deg, #c4b5fd, #67e8f9, #93c5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: #aebbd0;
        font-size: 15px;
        line-height: 1.8;
        max-width: 720px;
    }

    .eyebrow {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 30px;
        border: 1px solid rgba(103,232,249,0.25);
        background: rgba(103,232,249,0.07);
        color: #a5f3fc;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
    }

    .section-heading {
        font-size: 22px;
        font-weight: 750;
        color: #f8fafc;
        margin: 8px 0 4px;
    }

    .section-subtitle {
        font-size: 13px;
        color: #94a3b8;
        margin-bottom: 18px;
    }

    .feature-card {
        background: linear-gradient(145deg, rgba(20,27,49,0.98), rgba(12,16,32,0.98));
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 20px;
        min-height: 145px;
        margin-bottom: 12px;
        animation: fadeUp 0.6s ease-out both;
        transition: transform 0.25s ease, border-color 0.25s ease;
    }

    .feature-card:hover {
        transform: translateY(-4px);
        border-color: rgba(167,139,250,0.6);
    }

    .feature-icon {
        font-size: 25px;
        margin-bottom: 10px;
    }

    .feature-title {
        color: #f1f5f9;
        font-weight: 700;
        font-size: 15px;
        margin-bottom: 7px;
    }

    .feature-desc {
        color: #94a3b8;
        font-size: 12px;
        line-height: 1.7;
    }

    .status-pill {
        display: inline-block;
        padding: 7px 12px;
        border-radius: 30px;
        color: #86efac;
        background: rgba(34,197,94,0.09);
        border: 1px solid rgba(34,197,94,0.23);
        font-size: 11px;
        font-weight: 700;
    }

    .stButton > button {
        border: 1px solid rgba(167,139,250,0.35);
        border-radius: 12px;
        background: linear-gradient(110deg, #6d28d9, #4f46e5);
        color: white;
        font-weight: 650;
        min-height: 43px;
        transition: all 0.22s ease;
    }

    .stButton > button:hover {
        border-color: #c4b5fd;
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(109,40,217,0.3);
        color: white;
    }

    .stDownloadButton > button {
        border-radius: 11px;
        background: rgba(30,41,59,0.8);
        border: 1px solid var(--border);
        color: #e2e8f0;
        min-height: 42px;
    }

    .stTextInput input, .stTextArea textarea {
        background: #0e1425;
        color: #f1f5f9;
        border: 1px solid rgba(148,163,184,0.22);
        border-radius: 11px;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #151b30, #0e1324);
        border: 1px solid var(--border);
        padding: 18px;
        border-radius: 16px;
        animation: fadeUp 0.5s ease-out both;
    }

    [data-testid="stMetricValue"] {
        color: #c4b5fd;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        background: rgba(30,41,59,0.45);
        padding: 10px 16px;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(109,40,217,0.25);
        border-bottom: 2px solid #a78bfa;
    }

    [data-testid="stChatMessage"] {
        border: 1px solid var(--border);
        border-radius: 16px;
        background: rgba(17,22,41,0.8);
        animation: fadeUp 0.35s ease-out;
    }

    hr {
        border-color: var(--border);
    }

    .footer {
        color: #64748b;
        font-size: 12px;
        text-align: center;
        padding: 25px 0 8px;
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "result" not in st.session_state:
    st.session_state.result = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "source_label" not in st.session_state:
    st.session_state.source_label = ""

if "last_error" not in st.session_state:
    st.session_state.last_error = None

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 10px 0 22px;">
            <div style="font-size: 32px;">✦</div>
            <div style="font-size: 22px;font-weight:800;">
                NeuroView <span style="color:#a78bfa;">AI</span>
            </div>
            <div style="color:#94a3b8;font-size:12px;margin-top:5px;">
                INTELLIGENT VIDEO WORKSPACE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### ⚙️ Preferences")

    language = st.selectbox(
        "Transcription language",
        ["english", "hinglish"],
        format_func=lambda x: "English" if x == "english" else "Hinglish",
    )

    enable_tts = st.toggle("🔊 Enable speech controls", value=True)

    st.divider()

    st.markdown("### 🧩 AI Modules")

    st.markdown(
        """
        <div style="line-height:2.3;font-size:13px;">
        <span style="color:#86efac;">●</span> Audio transcription<br>
        <span style="color:#86efac;">●</span> AI summarization<br>
        <span style="color:#86efac;">●</span> Action extraction<br>
        <span style="color:#86efac;">●</span> Transcript Q&A<br>
        <span style="color:#86efac;">●</span> Text-to-speech
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if st.button("🗑️ Clear workspace", use_container_width=True):
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.source_label = ""
        st.session_state.last_error = None
        st.rerun()

    st.caption("NeuroView AI • Your video, understood.")

# --------------------------------------------------
# HERO
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <span class="eyebrow">✦ YOUR PERSONAL AI VIDEO ASSISTANT</span>
        <div class="hero-title">
            Turn hours of video into<br>
            <span class="gradient-text">minutes of insight.</span>
        </div>
        <div class="hero-subtitle">
            Transcribe, summarize, extract decisions and action items,
            and chat with your video using AI — all in one workspace.
        </div>
        <br>
        <span class="status-pill">● AI WORKSPACE READY</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# SOURCE INPUT
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">🎬 Start a new analysis</div>'
    '<div class="section-subtitle">Paste a video link or upload a media file.</div>',
    unsafe_allow_html=True,
)

source_mode = st.radio(
    "Choose input method",
    ["YouTube / media URL", "Upload local file"],
    horizontal=True,
    label_visibility="collapsed",
)

source = ""
uploaded_file = None

if source_mode == "YouTube / media URL":
    source = st.text_input(
        "Video URL",
        placeholder="https://www.youtube.com/watch?v=...",
        help="Enter a URL supported by your existing audio processing pipeline.",
    )
else:
    uploaded_file = st.file_uploader(
        "Upload a video or audio file",
        type=["mp4", "mov", "mkv", "webm", "mp3", "wav", "m4a", "mpeg", "mpga"],
        help="The file is processed by your existing transcription pipeline.",
    )

left, right = st.columns([1, 1])

with left:
    process_clicked = st.button(
        "✨ Analyze Video",
        use_container_width=True,
        type="primary",
    )

with right:
    st.markdown(
        """
        <div style="padding:12px 4px;color:#94a3b8;font-size:12px;">
            ⚡ Transcription &nbsp; · &nbsp; 🧠 AI insights &nbsp; · &nbsp; 💬 Chat
        </div>
        """,
        unsafe_allow_html=True,
    )

if process_clicked:
    if source_mode == "YouTube / media URL" and not source.strip():
        st.warning("Please enter a video URL first.")

    elif source_mode == "Upload local file" and uploaded_file is None:
        st.warning("Please upload a video or audio file first.")

    else:
        temp_path = None

        try:
            if source_mode == "Upload local file":
                suffix = Path(uploaded_file.name).suffix or ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix,
                ) as temp_file:
                    temp_file.write(uploaded_file.getbuffer())
                    temp_path = temp_file.name

                source_to_process = temp_path
                source_label = uploaded_file.name
            else:
                source_to_process = source.strip()
                source_label = source.strip()

            with st.status(
                "🚀 Processing your video...",
                expanded=True,
            ) as status:
                st.write("🎧 Extracting audio and preparing transcription...")
                st.write("🧠 Generating summary and key insights...")
                st.write("🔎 Building your transcript search system...")

                result = run_pipeline(source_to_process, language)

                status.update(
                    label="✅ Video analysis complete!",
                    state="complete",
                    expanded=False,
                )

            st.session_state.result = result
            st.session_state.chat_history = []
            st.session_state.source_label = source_label
            st.session_state.last_error = None

            st.toast("Your AI analysis is ready!", icon="🎉")

        except Exception as e:
            st.session_state.last_error = str(e)
            st.error(f"Could not process the video: {e}")

        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

if st.session_state.last_error:
    with st.expander("View error details"):
        st.code(st.session_state.last_error)

# --------------------------------------------------
# RESULTS WORKSPACE
# --------------------------------------------------

result = st.session_state.result

if result:
    st.divider()

    st.markdown(
        '<div class="section-heading">✨ Your intelligence dashboard</div>'
        '<div class="section-subtitle">Your video has been converted into searchable knowledge.</div>',
        unsafe_allow_html=True,
    )

    transcript = result.get("transcript", "") or ""
    summary = result.get("summary", "") or ""

    word_count = len(transcript.split())
    char_count = len(transcript)
    question_count = len(st.session_state.chat_history) // 2

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("📝 Transcript words", f"{word_count:,}")
    m2.metric("🔡 Characters", f"{char_count:,}")
    m3.metric("💬 Chat exchanges", question_count)
    m4.metric(
        "🧠 Analysis",
        "Complete",
        delta="Ready",
    )

    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-icon">🎞️</div>
            <div class="feature-title">{result.get("title", "Video Analysis")}</div>
            <div class="feature-desc">
                Source: {st.session_state.source_label}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main navigation tabs
    tab_summary, tab_transcript, tab_insights, tab_chat, tab_export = st.tabs(
        [
            "✨ Overview",
            "📄 Transcript",
            "🧠 AI Insights",
            "💬 Ask Your Video",
            "📥 Export",
        ]
    )

    # ----------------------------------------------
    # OVERVIEW TAB
    # ----------------------------------------------

    with tab_summary:
        st.markdown("### 🪄 AI-generated summary")
        st.write(summary if summary else "No summary was generated.")

        col1, col2 = st.columns(2)

        with col1:
            if enable_tts and st.button(
                "🔊 Listen to summary",
                key="speak_summary",
                use_container_width=True,
            ):
                try:
                    speak_text(str(summary))
                    st.toast("Speech playback finished.", icon="🔊")
                except Exception as e:
                    st.error(f"Speech playback failed: {e}")

        with col2:
            st.download_button(
                "⬇️ Download summary",
                data=str(summary),
                file_name="video_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )

        st.markdown("### 🚀 Quick highlights")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(
                """
                <div class="feature-card">
                    <div class="feature-icon">✅</div>
                    <div class="feature-title">Action Items</div>
                    <div class="feature-desc">Practical tasks and next steps.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                """
                <div class="feature-card">
                    <div class="feature-icon">🔑</div>
                    <div class="feature-title">Key Decisions</div>
                    <div class="feature-desc">Important conclusions and judgments.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c3:
            st.markdown(
                """
                <div class="feature-card">
                    <div class="feature-icon">❓</div>
                    <div class="feature-title">Open Questions</div>
                    <div class="feature-desc">Questions identified in the transcript.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ----------------------------------------------
    # TRANSCRIPT TAB
    # ----------------------------------------------

    with tab_transcript:
        st.markdown("### 📄 Full transcript")

        search_term = st.text_input(
            "🔎 Find a word or phrase",
            placeholder="Search inside your transcript...",
            key="transcript_search",
        )

        if search_term:
            matches = [
                line for line in transcript.splitlines()
                if search_term.lower() in line.lower()
            ]

            if matches:
                st.success(f"Found {len(matches)} matching line(s).")
                st.text("\n".join(matches[:200]))
            else:
                st.info("No matching lines found.")
        else:
            st.text_area(
                "Transcript text",
                value=transcript,
                height=400,
                key="transcript_display",
            )

        st.download_button(
            "⬇️ Download full transcript",
            data=transcript,
            file_name="video_transcript.txt",
            mime="text/plain",
            use_container_width=True,
        )

    # ----------------------------------------------
    # AI INSIGHTS TAB
    # ----------------------------------------------

    with tab_insights:
        st.markdown("### ✅ Action items")
        st.markdown(
            '<div class="feature-card">',
            unsafe_allow_html=True,
        )
        st.write(result.get("action_items", "No action items found."))
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### 🔑 Key decisions")
        st.markdown(
            '<div class="feature-card">',
            unsafe_allow_html=True,
        )
        st.write(result.get("key_decisions", "No decisions found."))
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### ❓ Open questions")
        st.markdown(
            '<div class="feature-card">',
            unsafe_allow_html=True,
        )
        st.write(result.get("open_questions", "No open questions found."))
        st.markdown("</div>", unsafe_allow_html=True)

        insight_report = (
            f"VIDEO: {result.get('title', '')}\n\n"
            f"SUMMARY:\n{summary}\n\n"
            f"ACTION ITEMS:\n{result.get('action_items', '')}\n\n"
            f"KEY DECISIONS:\n{result.get('key_decisions', '')}\n\n"
            f"OPEN QUESTIONS:\n{result.get('open_questions', '')}\n"
        )

        st.download_button(
            "📥 Download AI insights report",
            data=insight_report,
            file_name="ai_insights_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

    # ----------------------------------------------
    # CHAT TAB
    # ----------------------------------------------

    with tab_chat:
        st.markdown("### 💬 Chat with your video")
        st.caption(
            "Ask questions about the transcript. Answers are generated using your existing RAG pipeline."
        )

        for i, message in enumerate(st.session_state.chat_history):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if (
                    message["role"] == "assistant"
                    and enable_tts
                ):
                    if st.button(
                        "🔊 Speak answer",
                        key=f"speak_answer_{i}",
                    ):
                        try:
                            speak_text(message["content"])
                        except Exception as e:
                            st.error(f"Speech playback failed: {e}")

        question = st.chat_input(
            "Ask anything about your video..."
        )

        if question:
            st.session_state.chat_history.append(
                {"role": "user", "content": question}
            )

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching the transcript and generating an answer..."):
                    try:
                        answer = ask_question(
                            result["rag_chain"],
                            question,
                        )

                        answer = str(answer)
                        st.markdown(answer)

                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": answer,
                            }
                        )

                        if enable_tts:
                            if st.button(
                                "🔊 Speak this answer",
                                key=f"speak_latest_{len(st.session_state.chat_history)}",
                            ):
                                speak_text(answer)

                    except Exception as e:
                        st.error(f"Could not generate an answer: {e}")

            st.rerun()

        if st.session_state.chat_history:
            chat_text = "\n\n".join(
                f"{m['role'].upper()}: {m['content']}"
                for m in st.session_state.chat_history
            )

            st.download_button(
                "⬇️ Download conversation",
                data=chat_text,
                file_name="video_chat.txt",
                mime="text/plain",
                use_container_width=True,
            )

    # ----------------------------------------------
    # EXPORT TAB
    # ----------------------------------------------

    with tab_export:
        st.markdown("### 📦 Export your work")
        st.write(
            "Download the outputs from this analysis for your notes, reports, or presentations."
        )

        full_report = (
            f"NEUROVIEW AI — VIDEO REPORT\n"
            f"{'=' * 40}\n\n"
            f"TITLE:\n{result.get('title', '')}\n\n"
            f"SUMMARY:\n{summary}\n\n"
            f"ACTION ITEMS:\n{result.get('action_items', '')}\n\n"
            f"KEY DECISIONS:\n{result.get('key_decisions', '')}\n\n"
            f"OPEN QUESTIONS:\n{result.get('open_questions', '')}\n\n"
            f"TRANSCRIPT:\n{transcript}\n"
        )

        st.download_button(
            "📦 Download complete report",
            data=full_report,
            file_name="neuroview_complete_report.txt",
            mime="text/plain",
            type="primary",
            use_container_width=True,
        )

        st.download_button(
            "📄 Download transcript only",
            data=transcript,
            file_name="transcript.txt",
            mime="text/plain",
            use_container_width=True,
        )

        st.download_button(
            "✨ Download summary only",
            data=summary,
            file_name="summary.txt",
            mime="text/plain",
            use_container_width=True,
        )

else:
    # Landing-page feature cards
    st.markdown(
        '<div class="section-heading">🧩 Everything you need, in one place</div>'
        '<div class="section-subtitle">Your AI-powered video workflow.</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    cards = [
        (
            col1,
            "🎧",
            "Smart Transcription",
            "Convert supported video and audio into text using your existing transcription pipeline.",
        ),
        (
            col2,
            "🧠",
            "Instant Intelligence",
            "Generate summaries, decisions, action items and questions from your transcript.",
        ),
        (
            col3,
            "💬",
            "Ask Anything",
            "Use retrieval-augmented generation to ask questions about the processed video.",
        ),
    ]

    for column, icon, title, description in cards:
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <div class="feature-title">{title}</div>
                    <div class="feature-desc">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">🚀 How to get started</div>
            <div class="feature-desc">
                1. Enter a supported video URL or upload a local file.<br>
                2. Choose your transcription language.<br>
                3. Click Analyze Video and wait for processing to finish.<br>
                4. Explore your summary, insights, transcript, and AI chat.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        NEUROVIEW AI &nbsp;·&nbsp; INTELLIGENT VIDEO ASSISTANT<br>
        Built with Python, Streamlit, Whisper, LangChain and Groq
    </div>
    """,
    unsafe_allow_html=True,
)
