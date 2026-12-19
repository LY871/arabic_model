import re
from datetime import datetime
from pathlib import Path
import time
import sqlite3
import torch
import plotly.express as px
import pandas as pd
import streamlit as st
import audio_recorder_streamlit as recorder
from PIL import Image
import db_functions as db
from gec_model_loader import load_gec_model
from llm_analyzer import analyze_with_llm, groq_key_available
from transcriber import process_transcription, transcribe_with_groq
from config import ASR_BACKEND, GROQ_WHISPER_MODEL
import random
import hashlib
import json

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "app.db"



def show_image(path, **kwargs):
    """Show an image if the file exists; skip it quietly if the images folder is missing."""
    if Path(path).exists():
        st.image(path, **kwargs)


def setup_page():
    st.set_page_config(
        page_title="An Intelligent Assistant for Arabic Learners",
        layout="wide",
        initial_sidebar_state="expanded",
    )

setup_page()



default_session_state = {
    "logged_in": False,
    "user_id": None,
    "username": None,
    "level": "A1",
    "current_topic": None,  # Changed from selected_topic
    "current_page": "login",
}

for key, value in default_session_state.items():
    if key not in st.session_state:
        st.session_state[key] = value


_whisper_model = None
_gec_tokenizer = None
_gec_model = None


@st.cache_resource(show_spinner=True, hash_funcs={torch.nn.Module: id})
def get_ai_models():
    global _whisper_model, _gec_tokenizer, _gec_model

    with st.spinner("Loading AI models..."):

        # Load Whisper only if not loaded
        # (with ASR_BACKEND = "groq", Whisper runs on Groq's servers and nothing is loaded here)
        if ASR_BACKEND == "local" and _whisper_model is None:
            from whisper_model_loader import load_whisper_model
            _whisper_model = load_whisper_model()

        # Load GEC only if not loaded
        if _gec_model is None or _gec_tokenizer is None:
            _gec_tokenizer, _gec_model = load_gec_model()

    return _whisper_model, _gec_tokenizer, _gec_model


@st.cache_data
def _read_topics():
    with open(Path(__file__).resolve().parent / "topics.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_topics_from_file():
    """Load topics from topics.json file (read once, then cached)"""
    try:
        return _read_topics()
    except Exception as e:
        st.error(f"Error loading topics: {e}")
        return {"A1": [], "A2": [], "B1": []}


def get_random_topic(level):
    """Get a random topic for the given level"""
    topics_data = load_topics_from_file()
    topics_list = topics_data.get(level, [])
    if topics_list:
        return random.choice(topics_list)
    return "موضوع عام"


def show_login_page():
    login_style = """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    [data-testid="stVerticalBlock"] > div:has(div.stTabs) {
        background-color: white; 
        border-radius: 25px;
        padding: 40px !important;
        box-shadow: 0 15px 35px rgba(0,0,0,0.1);
        max-width: 900px;
        margin: auto;
    }

    div[data-testid="stVerticalBlock"] > div {
        gap: 0.5rem !important;
    }

    h2 {
        color: #4B0082 !important;
        font-family: 'Segoe UI', sans-serif;
        margin-top: 0px !important;
        margin-bottom: 10px !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }

    .stButton > button {
        width: 100px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 5px;
        font-weight: bold;
        margin-top: 15px;
    }
    </style>
    """
    st.markdown(login_style, unsafe_allow_html=True)

    # إضافة الصورتين في المنطقة العلوية (المنطقة الخضراء)
    col1, col2, col3 = st.columns([1, 3, 1])
    
    with col1:
        show_image("images/it-logo.png", width=90)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )
    
    with col2:
        pass
    
    with col3:
        show_image("images/yu_logo.png", width=85)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    _, col_main, _ = st.columns([0.1, 5, 0.1])

    with col_main:
        col_img, col_content = st.columns([1, 1.5], gap="large")

        with col_img:
            show_image("images/image-1.png", width="stretch")

        with col_content:
            st.markdown("## Intelligent Arabic Assistant")
            st.markdown("<p style='color: #666; margin-bottom: 20px;'>Welcome back! Please login to continue</p>", unsafe_allow_html=True)

            tab1, tab2 = st.tabs(["Login", "Create Account"])

            with tab1:
                username = st.text_input("Username", key="login_user")
                password = st.text_input("Password", type="password", key="login_pass")
                if st.button("Login", key="login_button"):
                    if not username or not password:
                        st.error("Please enter both username and password")
                    else:
                        user = db.login_user(username, password)
                        if user:
                            st.session_state.logged_in = True
                            st.session_state.user_id = user["user_id"]
                            st.session_state.username = user["username"]
                            st.session_state.level = user["level"]
                            st.session_state.current_page = "main"
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")

            with tab2:
                new_username = st.text_input("Choose a username", key="signup_user_tab")
                new_email = st.text_input("Email", key="signup_email_tab")
                new_password = st.text_input("Choose a password", type="password", key="signup_pass_tab")
                level = st.selectbox("Select your level", ["A1", "A2", "B1"], key="signup_level_tab")
                if st.button("Sign Up", key="signup_btn_tab"):
                    if not new_username.strip():
                        st.error("Username is required")
                    elif not new_email.strip() or '@' not in new_email:
                        st.error("Please enter a valid email address")
                    elif len(new_password) < 6:
                        st.error("Password must be at least 6 characters long")
                    else:
                        success = db.create_user(new_username.strip(), new_email.strip(), new_password, level)
                        if success:
                            st.success("Account created successfully! Please log in.")
                        else:
                            st.error("Username or email already exists.")



def save_analysis_to_db(original_text, llm_result):
    word_count = len(re.findall(r"\b\w+\b", original_text))
    error_rate = (
        (llm_result.error_summary.total_errors / word_count * 100)
        if word_count > 0
        else 0
    )

    history_entry = {
        "timestamp": datetime.now().isoformat(),
        "topic": st.session_state.current_topic,  # Changed from selected_topic
        "original_text": original_text,
        "corrected_text": llm_result.final_corrected_text,
        "total_errors": llm_result.error_summary.total_errors,
        "word_count": word_count,
        "char_count": len(original_text),
        "error_rate": error_rate,
        "grammar_errors": llm_result.error_summary.grammar,
        "spelling_errors": llm_result.error_summary.spelling,
        "morphology_errors": llm_result.error_summary.morphology,
        "style_improvements": llm_result.error_summary.style,
        "errors_detail": [
            {
                "type": err.main_type,
                "span": err.span,
                "corrected": err.corrected,
                "explanation": err.explanation,
            }
            for err in llm_result.errors
        ],
    }
    db.save_recording(st.session_state.user_id, history_entry)
    st.success("Analysis results saved successfully to history.")


def render_results(original_text, llm_result):
    """Draw the corrected text, error summary and explanations."""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(
            "<h3 style='text-align:right;'>النص النهائي المصحح</h3>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div style='direction: rtl; text-align: right; border: 1px solid #ccc; padding: 15px; border-radius: 8px; background-color: #f9f9f9; font-weight: 1000; word-wrap: break-word;color: #000000;'>
                {llm_result.final_corrected_text}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            "<h3 style='text-align:right;'>النص الأصلي</h3>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div style='direction: rtl; text-align: right; border: 1px solid #ccc; padding: 15px; border-radius: 8px; background-color: #f9f9f9; word-wrap: break-word;color:#000000;font-weight: 1000;'>
                {original_text}
            </div>
            """,
            unsafe_allow_html=True,
        )

    error_summary = llm_result.error_summary
    st.markdown(
        """
        <div style='text-align: right; margin-top: 30px;'>
            <h3 style='margin: 0;'>ملخص الأخطاء 
                <span style='color: #666; font-size: 16px; font-weight: normal;'> | Summary of mistakes</span>
            </h3>
        </div>
    """,
        unsafe_allow_html=True,
    )

    cols_metrics = st.columns(5)

    cols_metrics[0].metric(
        "إجمالي الأخطاء | Total errors",
        error_summary.total_errors,
        delta_color="inverse",
    )
    cols_metrics[1].metric("قواعد | Grammar", error_summary.grammar)
    cols_metrics[2].metric("تهجئة | Spelling", error_summary.spelling)
    cols_metrics[3].metric("الصرف | Morphology", error_summary.morphology)
    cols_metrics[4].metric("الأسلوب | Style", error_summary.style)

    with st.expander(
        "تفاصيل الأخطاء والشروحات | Error details and explanations"
    ):
        for i, err in enumerate(llm_result.errors):
            st.markdown(
                f"""
                <div style='direction: rtl; text-align: right; margin-bottom: 10px; padding: 10px; border-bottom: 1px dashed #ddd;'>
                    <p style='margin:0; font-weight:bold; color:#4B0082;'>
                        {i+1}. نوع الخطأ: {err.main_type} | Error type: {err.main_type}
                    </p>
                    <p style='margin:0;'>
                        <span style='color:#FF4B4B; font-weight:600;'>الأصل: {err.span} | Original: {err.span}</span> &rarr;
                        <span style='color:#28a745; font-weight:600;'>التصحيح: {err.corrected} | Corrected: {err.corrected}</span>
                    </p>
                    <p style='margin:5px 0 0 0; color:#555;'>شرح: {err.explanation} | Explanation: {err.explanation}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def show_main_page():
    mainpage='''
    <style>
    .stApp{
    background: #FFFFFF;}
    </style>'''
    col1, col2, col3 = st.columns([1, 3, 1])
    st.markdown(mainpage, unsafe_allow_html=True)
    with col1:
        show_image("images/it-logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style='
                text-align: center;
            '>
                <h1 style='
                    color: #4B0082;
                    font-size: 30px;
                    font-weight: bold;
                    margin: 0;
                '>
                    An Intelligent Assistant for Arabic Learners
                </h1>
                <p style='
                    font-size: 18px;
                    color: gray;
                    margin: 5px 0 0 0;
                '>
                    Improve your Arabic Grammar and speaking skills
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        show_image("images/yu_logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    
    st.markdown(
    f"""
    <div style="
        width: 100%;
        direction: rtl;
        text-align: left;
        margin-top: 20px;
        margin-bottom: 20px;
    ">
        <h2 style="
            color: #4B0082;
            font-size: 18px;
            margin: 0;
        ">
            أهلا،
            <span style="direction: ltr; unicode-bidi: isolate;">
                {st.session_state.username}
            </span>
            👋
        </h2>
    </div>
    """,
    unsafe_allow_html=True
)


    
    st.markdown(
        "<hr style='border: 1px solid #E0E0E0; width: 60%; margin: 20px auto;'/>",
        unsafe_allow_html=True
    )

   
    # Give the learner a topic straight away (previously it stayed empty until the sidebar button was clicked)
    if not st.session_state.current_topic:
        st.session_state.current_topic = get_random_topic(st.session_state.level)

    # Display current topic
    if st.session_state.current_topic:
        st.markdown(
            f"""
            <div style='background-color: #f0f8ff; padding: 20px; border-radius: 10px; border-right: 4px solid #4B0082; margin: 20px 0; direction: rtl; text-align: right;'>
                <h3 style='color: #4B0082; margin: 0 0 10px 0;'>📝 الموضوع المختار | Selected Topic</h3>
                <p style='font-size: 16px; color: #333; line-height: 1.8; margin: 0;'>{st.session_state.current_topic}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Button to get new topic
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🔄 اختر موضوع جديد | Get New Topic", width="stretch"):
                st.session_state.current_topic = get_random_topic(st.session_state.level)
                st.rerun()

    try:
        whisper_model, gec_tokenizer, gec_model = get_ai_models()
    except Exception as e:
        if ASR_BACKEND == "local":
            st.error("فشل في تحميل نماذج الذكاء الاصطناعي. قد تكون غير متاحة.")
            st.code(e)
            return
        # Cloud mode: keep the app usable without the GEC pre-correction step
        whisper_model, gec_tokenizer, gec_model = None, None, None
        st.warning(f"GEC model unavailable, continuing with the LLM correction only. ({e})")

    # Show the "loaded" message once per session instead of blocking every rerun for 5 s
    if not st.session_state.get("models_loaded_msg_shown"):
        st.toast("AI models loaded successfully!")
        st.session_state.models_loaded_msg_shown = True
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    st.markdown(
        "<h3 style='text-align: center;'>Record your voice and get instant feedback on your Arabic.</h3>",
        unsafe_allow_html=True,
    )

    if not groq_key_available():
        st.error(
            "GROQ_API_KEY not found. On your computer: put a file named exactly `.env` containing "
            "`GROQ_API_KEY=your_key` next to app.py and restart Streamlit. "
            "On Streamlit Community Cloud: app Settings → Secrets → `GROQ_API_KEY = \"your_key\"`."
        )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        audio_data = recorder.audio_recorder(
            text="Click to record", recording_color="#FF4B4B", neutral_color="#6C6C6C"
        )

    if audio_data is not None:
        st.audio(audio_data, format="audio/wav")

        # The recorder returns the same audio on every rerun (any click on this page).
        # Process each recording once; afterwards just redraw the stored result.
        audio_hash = hashlib.sha1(audio_data).hexdigest()
        last = st.session_state.get("last_analysis")
        if last and last["hash"] == audio_hash:
            if last["llm_result"]:
                render_results(last["original_text"], last["llm_result"])
            elif last["original_text"]:
                st.error("The grammar analysis step (Groq) failed for this recording. Record again to retry.")
                st.markdown("**Transcription:** " + last["original_text"])
            return

        progress_text = st.empty()
        progress_bar = st.progress(0)

        try:
            progress_text.text("Step 1/3: Transcribing audio with Whisper...")

            if ASR_BACKEND == "local":
                transcription_result = process_transcription(whisper_model, audio_data)
            else:
                transcription_result = transcribe_with_groq(audio_data, GROQ_WHISPER_MODEL)

            progress_bar.progress(33)

            if not transcription_result or not transcription_result["text"]:
                st.session_state.last_analysis = {"hash": audio_hash, "original_text": "", "llm_result": None}
                st.warning("Could not transcribe the audio.")
                return

            original_text = transcription_result["text"]

            progress_text.text("Step 2/3: Applying GEC correction...")
            if gec_model is not None:
                with torch.inference_mode():
                    # AraBART accepts at most 1024 tokens; truncate very long transcripts instead of crashing
                    inputs = gec_tokenizer.encode(
                        original_text, return_tensors="pt", truncation=True, max_length=1024
                    ).to(device)
                    outputs = gec_model.generate(inputs, max_length=512)
                pre_corrected_text = gec_tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                pre_corrected_text = original_text
            progress_bar.progress(66)

            progress_text.text("Step 3/3: Running detailed LLM analysis...")
            llm_result = analyze_with_llm(
                original_text=original_text,
                pre_corrected_text=pre_corrected_text,
                topic=st.session_state.current_topic,  # Changed from selected_topic
                L1_mother_tongue="الإنجليزية",
            )
            progress_bar.progress(100)
            st.session_state.last_analysis = {
                "hash": audio_hash, "original_text": original_text, "llm_result": llm_result
            }

            if not llm_result:
                st.error(
                    "The grammar analysis step (Groq) failed, so nothing was saved. "
                    "Check GROQ_API_KEY in .env and the error printed in the terminal."
                )
                st.markdown("**Transcription:** " + original_text)

            if llm_result:
                save_analysis_to_db(original_text, llm_result)

                render_results(original_text, llm_result)

        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")
            import traceback

            st.code(traceback.format_exc())

        finally:
            progress_bar.empty()
            progress_text.empty()


def get_user_summary():
    conn = db.get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT COUNT(*), SUM(word_count), AVG(word_count)
        FROM recordings
        WHERE user_id = ?
    """,
        (st.session_state.user_id,),
    )
    total_sessions, total_words, avg_word_count = cursor.fetchone()

    cursor.execute(
        """
        SELECT AVG(error_rate) FROM (
            SELECT (CAST(total_errors AS REAL) * 100 / word_count) AS error_rate
            FROM recordings
            WHERE user_id = ? AND word_count > 0
            ORDER BY timestamp DESC
            LIMIT 5
        )
    """,
        (st.session_state.user_id,),
    )

    avg_last_5_tuple = cursor.fetchone()
    avg_last_5 = (
        avg_last_5_tuple[0]
        if avg_last_5_tuple and avg_last_5_tuple[0] is not None
        else 0.0
    )

    cursor.execute(
        """
        SELECT AVG(CAST(total_errors AS REAL) * 100 / word_count)
        FROM recordings
        WHERE user_id = ? AND word_count > 0
    """,
        (st.session_state.user_id,),
    )

    avg_overall_tuple = cursor.fetchone()
    avg_overall = (
        avg_overall_tuple[0]
        if avg_overall_tuple and avg_overall_tuple[0] is not None
        else 0.0
    )

    conn.close()

    return {
        "total_sessions": total_sessions or 0,
        "total_words": total_words or 0,
        "avg_word_count": avg_word_count or 0.0,
        "avg_last_5": avg_last_5,
        "avg_overall": avg_overall,
    }


def get_user_sessions():
    conn = db.get_db_connection()
    df = pd.read_sql_query(
        """
        SELECT timestamp, topic, original_text, corrected_text, total_errors, word_count,
               grammar_errors, spelling_errors, morphology_errors, style_improvements
        FROM recordings
        WHERE user_id = ?
        ORDER BY timestamp ASC
    """,
        conn,
        params=(st.session_state.user_id,),
    )
    conn.close()
    return df


def show_analytics_page():
    col1, col2, col3 = st.columns([1, 3, 1])

    with col1:
        show_image("images/it-logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style='
                text-align: center;
            '>
                <h1 style='
                    color: #4B0082;
                    font-size: 30px;
                    font-weight: bold;
                    margin: 0;
                '>
                    An Intelligent Assistant for Arabic Learners
                </h1>
                
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        show_image("images/yu_logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    
    st.markdown(
        """
        <div style='
            width: 100%;
            text-align: center;
            margin-bottom: 10px;
        '>
            <h2 style='
                color: #4B0082;
                font-size: 22px;
                font-weight: bold;
                margin: 0;
            '>
                لوحة أداء المستخدم | User Performance Dashboard
            </h2>
            <p style='
                font-size: 18px;
                color: gray;
                margin: 5px 0 0 0;
            '>
                راجع تقدمك واستعرض نقاط الضعف والقوة
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


    try:
        summary_data = get_user_summary()
        raw_data = get_user_sessions()
    except Exception as e:
        st.error(f"فشل في تحميل الإحصائيات: {e}")
        return

    if raw_data.empty:
        st.info("لا توجد جلسات مسجلة بعد. ابدأ بالتسجيل لترى تقدمك!")
        return

    df = raw_data.copy()
    df["error_rate"] = (df["total_errors"] / df["word_count"]) * 100
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    total_sessions = summary_data["total_sessions"]
    total_words = summary_data["total_words"]
    avg_word_count = summary_data["avg_word_count"]
    avg_error_rate = summary_data["avg_overall"]
    avg_last_error_rate = summary_data["avg_last_5"]

    improvement_delta = avg_error_rate - avg_last_error_rate
    delta_percentage = (
        (improvement_delta / avg_error_rate) * 100 if avg_error_rate > 0 else 0
    )

    recent_progress_color = "normal" if improvement_delta < 0 else "inverse"

    improvement_percentage_color = "normal" if improvement_delta < 0 else "inverse"

    cols_base = st.columns(2)
    cols_base[0].metric("إجمالي الجلسات | Total Sessions", total_sessions)
    cols_base[1].metric("إجمالي الكلمات المسجلة | Total Words Recorded", total_words)

    cols_progress = st.columns(3)

    cols_progress[0].metric(
        "متوسط معدل الأخطاء العام | Overall Avg Error Rate",
        f"{avg_error_rate:.2f}%",
        help="""
        This metric represents the average error rate of user across all results.
        A lower percentage indicates a better performance of user.

        يوضح هذا المؤشر متوسط (معدل) نسبة الأخطاء للمستخدم في جميع النتائج.
        كلما كانت النسبة أقل، كان أداء المستخدم أفضل.
    """
)


    cols_progress[1].metric(
        "التقدم الأخير | Recent Progress",
        f"{avg_last_error_rate:.2f}%",
        delta=f"{improvement_delta:.2f}%",
        delta_color=recent_progress_color,
        help=" أخضر = التقدم الاخير يتحسن (معدل الأخطاء أقل) | 🔴 أحمر = التقدم الاخير يحتاج تحسين (معدل الأخطاء أعلى) 🟢",
    )

    cols_progress[2].metric(
        "نسبة التحسن | Improvement Percentage",
        f"{delta_percentage:.1f}%",
        delta_color=improvement_percentage_color,
        help="  أخضر = الأداء أفضل | 🔴 أحمر = أداء التحسن ينخفض 🟢",
    )

    st.markdown(
        "<h3 style='text-align:left; margin-top: 30px;'>الرسوم البيانية | Charts</h3>",
        unsafe_allow_html=True,
    )
    tab1, tab2 = st.tabs(
        ["التسلسل الزمني | Timeline", "توزيع أنواع الأخطاء | Error Type Distribution"]
    )

    with tab1:
        st.markdown(
            "<h4 style='text-align:left;'>معدل الأخطاء عبر الوقت | Error Rate Over Time</h4>",
            unsafe_allow_html=True,
        )
        fig_rate = px.line(
            df,
            x="timestamp",
            y="error_rate",
            title="معدل الأخطاء عبر الوقت | Error Rate Over Time",
            labels={
                "timestamp": "التاريخ | Date",
                "error_rate": "معدل الخطأ (%) | Error Rate (%)",
            },
            markers=True,
        )
        fig_rate.update_traces(
            line=dict(color="#4B0082", width=3), marker=dict(color="#8A2BE2", size=8)
        )
        fig_rate.update_layout(
            title_x=0.5,
            yaxis_title="معدل الخطأ (%) | Error Rate (%)",
            xaxis_title="التاريخ | Date",
            showlegend=False,
        )
        st.plotly_chart(fig_rate, width="stretch")

    with tab2:
        st.markdown(
            "<h4 style='text-align:left;'>التوزيع التراكمي لأنواع الأخطاء | Cumulative Error Type Distribution</h4>",
            unsafe_allow_html=True,
        )

        error_types = [
            "grammar_errors",
            "spelling_errors",
            "morphology_errors",
            "style_improvements",
        ]
        error_sums = df[error_types].sum().reset_index()
        error_sums.columns = ["Error Type", "Count"]

        error_type_translations = {
            "grammar_errors": "أخطاء القواعد | Grammar Errors",
            "spelling_errors": "أخطاء الإملاء | Spelling Errors",
            "morphology_errors": "أخطاء الصرف | Morphology Errors",
            "style_improvements": "تحسينات الأسلوب | Style Improvements",
        }

        error_sums["Error Type"] = error_sums["Error Type"].map(error_type_translations)

        color_map = {
            "أخطاء القواعد | Grammar Errors": "#6A5ACD",
            "أخطاء الإملاء | Spelling Errors": "#9370DB",
            "أخطاء الصرف | Morphology Errors": "#BA55D3",
            "تحسينات الأسلوب | Style Improvements": "#4B0082",
        }

        max_error_type = error_sums.iloc[error_sums["Count"].idxmax()]["Error Type"]
        color_map[max_error_type] = "#FF6348"

        fig_dist = px.bar(
            error_sums,
            y="Error Type",
            x="Count",
            orientation="h",
            title="إجمالي عدد كل نوع من الأخطاء | Total Count of Each Error Type",
            labels={
                "Error Type": "نوع الخطأ | Error Type",
                "Count": "الإجمالي | Total Count",
            },
            color="Error Type",
            color_discrete_map=color_map,
            height=350,
        )
        fig_dist.update_layout(
            title_x=0.5,
            yaxis_title="نوع الخطأ | Error Type",
            xaxis_title="الإجمالي | Total Count",
            showlegend=False,
        )
        st.plotly_chart(fig_dist, width="stretch")


def show_about_page():
    
    col1, col2, col3 = st.columns([1, 3, 1])

    with col1:
        show_image("images/it-logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style='
                text-align: center;
            '>
                <h1 style='
                    color: #4B0082;
                    font-size: 30px;
                    font-weight: bold;
                    margin: 0;
                '>
                    An Intelligent Assistant for Arabic Learners
                </h1>
                
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        show_image("images/yu_logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    
    st.markdown(
        """
        <div style='text-align: center; margin-bottom: 10px;'>
            <h1 style='color: #4B0082; font-size: 22px; margin-bottom: 10px;'>Development Team</h1>
            <h2 style='color: #6A0DAD; font-size: 22px; margin-top: 0;'>فريق التطوير</h2>
        </div>
        <hr style='border: 1px solid #E0E0E0; width: 60%; margin: 20px auto;'/>
        """,
        unsafe_allow_html=True,
    )

    team_members = [
        {
            "name": "Leen Shraideh",
            "id": "2022905069",
            "university": "Yarmouk University",
            "majority": "Data Science and Artificial Intelligence",
            "year": "2022",
        },
        {
            "name": "Shahed Marashdeh",
            "id": "2022905049",
            "university": "Yarmouk University",
            "majority": "Data Science and Artificial Intelligence",
            "year": "2022",
        },
        {
            "name": "Liyan Alzoubi",
            "id": "2022905068",
            "university": "Yarmouk University",
            "majority": "Data Science and Artificial Intelligence",
            "year": "2022",
        },
    ]

    cols = st.columns(2)

    for i, member in enumerate(team_members):
        with cols[i % 2]:
            st.markdown(
                f"""
            <div style='direction: rtl; text-align: center; padding: 20px; border: 1px solid #e0e0e0; border-radius: 10px; margin: 10px; background-color: #f9f9f9;'>
                <div style='width: 80px; height: 80px; background-color: #4B0082; border-radius: 50%; margin: 0 auto 15px; display: flex; align-items: center; justify-content: center; color: white; font-size: 24px; font-weight: bold;'>
                    {member['name'][0]}
                </div>
                <h4 style='color: #4B0082; margin: 10px 0;'>{member['name']}</h4>
                <p style='color: #666; font-weight: bold; margin: 5px 0;'>{member['university']}</p>
                <p style='color: #555; font-size: 14px;'>{member['majority']}</p>
                <p style='color: #888; font-size: 12px;'>السنة الجامعية: {member['year']}</p>
                <p style='color: #888; font-size: 12px;'>الرقم الجامعي: {member['id']}</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("العودة إلى الصفحة الرئيسية", width="stretch"):
            st.session_state.current_page = "main"
            st.rerun()


def show_change_password_page():
    col1, col2, col3 = st.columns([1, 3, 1])

    with col1:
        show_image("images/it-logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style='
                text-align: center;
            '>
                <h1 style='
                    color: #4B0082;
                    font-size: 30px;
                    font-weight: bold;
                    margin: 0;
                '>
                    An Intelligent Assistant for Arabic Learners
                </h1>
                
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        show_image("images/yu_logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )
    st.markdown(
        """
        <h2 style='text-align: center; color: #4B0082;'>Change Password</h2>
        <p style='text-align: center; color: gray;'>تغيير كلمة المرور</p>
        <hr>
    """,
        unsafe_allow_html=True,
    )

    with st.form("change_password_form"):
        current_password = st.text_input(
            "Current Password", type="password", help="أدخل كلمة المرور الحالية"
        )
        new_password = st.text_input(
            "New Password", type="password", help="أدخل كلمة المرور الجديدة"
        )
        confirm_password = st.text_input(
            "Confirm New Password",
            type="password",
            help="أعد إدخال كلمة المرور الجديدة",
        )

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            submitted = st.form_submit_button(
                "Change Password | تغيير كلمة المرور", width="stretch"
            )

        if submitted:
            if not current_password or not new_password or not confirm_password:
                st.error("Please fill in all fields. | يرجى ملء جميع الحقول")
            elif new_password != confirm_password:
                st.error(
                    "New passwords do not match. | كلمات المرور الجديدة غير متطابقة"
                )
            elif len(new_password) < 6:
                st.error(
                    "New password must be at least 6 characters long. | يجب أن تكون كلمة المرور الجديدة 6 أحرف على الأقل"
                )
            else:
                try:
                    success = db.change_password(
                        st.session_state.user_id, current_password, new_password
                    )
                    if success:
                        st.success(
                            "Password changed successfully! | تم تغيير كلمة المرور بنجاح"
                        )
                        st.session_state.current_page = "main"
                        st.rerun()
                    else:
                        st.error(
                            "Current password is incorrect. | كلمة المرور الحالية غير صحيحة"
                        )
                except Exception as e:
                    st.error(
                        f"Error changing password: {e} | خطأ في تغيير كلمة المرور: {e}"
                    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button(
            "Back to Main Page | العودة إلى الصفحة الرئيسية", width="stretch"
        ):
            st.session_state.current_page = "main"
            st.rerun()


def show_help_page():
    col1, col2, col3 = st.columns([1, 3, 1])

    with col1:
        show_image("images/it-logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style='
                text-align: center;
            '>
                <h1 style='
                    color: #4B0082;
                    font-size: 30px;
                    font-weight: bold;
                    margin: 0;
                '>
                    An Intelligent Assistant for Arabic Learners
                </h1>
                
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        show_image("images/yu_logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    
    st.markdown(
        """
        <div style='text-align: center; margin-bottom: 10px;'>
            <h1 style='color: #4B0082; font-size: 22px; margin-bottom: 10px;'>Help & Instructions</h1>
            <h2 style='color: #666666; font-size: 22px; margin-top: 0;'>مساعدة وتعليمات التطبيق</h2>
        </div>
        <hr style='border: 1px solid #E0E0E0; width: 60%; margin: 20px auto;'/>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <div style='direction: rtl; text-align: right;'>
        <h3 style='color: #4B0082;'>كيفية استخدام التطبيق / How to Use the App:</h3>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("####  1. تسجيل الصوت / Recording:")
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin: 10px 0;'>
        <ul style='list-style-type: none; padding-right: 0;'>
            <li style='margin-bottom: 8px;'>• انقر على زر "Click to record" لتسجيل صوتك</li>
            <li style='margin-bottom: 8px;'>• تحدث باللغة العربية </li>
            <li style='margin-bottom: 8px;'>• سيتوقف التسجيل تلقائيا اذا توقفت عن الكلام</li>
        </ul>
        <p style='color: #666; margin-top: 10px;'><em>Press the "Click to record" button to start recording, speak clearly in Arabic, the recording will stop automatically if you stop speaking</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("####  2. تحليل النص / Analyzing the Text:")
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin: 10px 0;'>
        <ul style='list-style-type: none; padding-right: 0;'>
            <li style='margin-bottom: 8px;'>• سيتم تحويل صوتك إلى نص تلقائياً</li>
            <li style='margin-bottom: 8px;'>• سيقوم الذكاء الاصطناعي بتحليل النص وتصحيح الأخطاء</li>
            <li style='margin-bottom: 8px;'>• ستظهر النتائج في غضون ثوانٍ قليلة</li>
        </ul>
        <p style='color: #666; margin-top: 10px;'><em>Your voice will be automatically converted to text, AI will analyze the text and correct mistakes, results appear within a few seconds</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("####  3. مراجعة النتائج / Reviewing the Results:")
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin: 10px 0;'>
        <ul style='list-style-type: none; padding-right: 0;'>
            <li style='margin-bottom: 8px;'>• شاهد النص المصحح والنص الأصلي</li>
            <li style='margin-bottom: 8px;'>• اطلع على ملخص الأخطاء حسب النوع</li>
            <li style='margin-bottom: 8px;'>• اقرأ الشروحات التفصيلية لكل خطأ</li>
        </ul>
        <p style='color: #666; margin-top: 10px;'><em>View both the corrected and original text, check the summary of errors by type, read detailed explanations for each mistake</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("####  4. تتبع التقدم / Tracking Progress:")
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin: 10px 0;'>
        <ul style='list-style-type: none; padding-right: 0;'>
            <li style='margin-bottom: 8px;'>• استخدم "لوحة أداء المستخدم" لمشاهدة إحصائياتك</li>
            <li style='margin-bottom: 8px;'>• تتبع تحسنك عبر الوقت</li>
            <li style='margin-bottom: 8px;'>• حدد نقاط الضعف لتحسينها</li>
        </ul>
        <p style='color: #666; margin-top: 10px;'><em>Use the User Performance Dashboard to view your stats, track your improvement over time, identify weak points to improve</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        """
    <div style='direction: rtl; text-align: right;'>
        <h3 style='color: #4B0082;'>نصائح لتحسين مهاراتك / Tips to Improve Your Skills:</h3>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("#####  نصائح للتسجيل / Recording Tips:")
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #f0f8ff; padding: 15px; border-radius: 10px; border-right: 4px solid #4B0082; margin: 10px 0;'>
        <ul style='list-style-type: none; padding-right: 0;'>
            <li style='margin-bottom: 8px;'>• تحدث بوضوح وبطء مناسب</li>
            <li style='margin-bottom: 8px;'>• اختر مكاناً هادئاً للتسجيل</li>
            <li style='margin-bottom: 8px;'>• استخدم سماعات للحصول على أفضل جودة</li>
            <li style='margin-bottom: 8px;'>• جرب مواضيع مختلفة لتحسين مهاراتك</li>
        </ul>
        <p style='color: #666; margin-top: 10px;'><em>Speak clearly and at a moderate pace, choose a quiet place to record, use headphones for better quality, try different topics to improve your skills</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("#####  أنواع الأخطاء التي يتم اكتشافها / Types of Errors Detected:")
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #fff0f5; padding: 15px; border-radius: 10px; border-right: 4px solid #4B0082; margin: 10px 0;'>
        <ul style='list-style-type: none; padding-right: 0;'>
            <li style='margin-bottom: 8px;'><strong>قواعد النحو / Grammar:</strong> التراكيب النحوية والإعراب</li>
            <li style='margin-bottom: 8px;'><strong>الإملاء / Spelling:</strong> كتابة الكلمات بشكل صحيح</li>
            <li style='margin-bottom: 8px;'><strong>الصرف / Morphology:</strong> تصريف الأفعال والاشتقاق</li>
            <li style='margin-bottom: 8px;'><strong>الأسلوب / Style:</strong> تحسين طريقة التعبير</li>
        </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        """
    <div style='direction: rtl; text-align: right;'>
        <h3 style='color: #4B0082;'>الأسئلة الشائعة / FAQ:</h3>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "#####  لماذا لا يتم التعرف على صوتي؟ / Why is my voice not recognized?"
    )
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #f9f9f9; padding: 15px; border-radius: 10px; margin: 10px 0;'>
        <p>تأكد من أن الميكروفون يعمل بشكل صحيح، وتحدث بوضوح في مكان هادئ</p>
        <p style='color: #666;'><em>Make sure your microphone works properly and speak clearly in a quiet place</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("#####  كيف يمكنني تحسين مستواي؟ / How can I improve my level?")
    st.markdown(
        """
    <div style='direction: rtl; text-align: right; background-color: #f9f9f9; padding: 15px; border-radius: 10px; margin: 10px 0;'>
        <p>استخدم التطبيق بانتظام، وراجع الأخطاء السابقة، وجرب مواضيع مختلفة</p>
        <p style='color: #666;'><em>Use the app regularly, review past mistakes, and try different topics</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button(
            "العودة إلى الصفحة الرئيسية | Back to Main Page", width="stretch"
        ):
            st.session_state.current_page = "main"
            st.rerun()


def show_history_page():
    col1, col2, col3 = st.columns([1, 3, 1])

    with col1:
        show_image("images/it-logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style='
                text-align: center;
            '>
                <h1 style='
                    color: #4B0082;
                    font-size: 30px;
                    font-weight: bold;
                    margin: 0;
                '>
                    An Intelligent Assistant for Arabic Learners
                </h1>
              
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        show_image("images/yu_logo.png", width=75)
        st.markdown(
            "<div style='text-align: center; color: #4B0082; font-size: 18px;'></div>",
            unsafe_allow_html=True
        )

    
    st.markdown(
        """
        <div style='text-align: center; margin-bottom: 20px;'>
            <h1 style='color: #FFFFFF; font-size: 20px; font-weight: bold; margin: 0;'>
                السجل | History
            </h1>
        </div>
        <hr style='border: 1px solid #E0E0E0; width: 60%; margin: 20px auto;'/>
        """,
        unsafe_allow_html=True,
    )

    if "user_id" not in st.session_state:
        st.warning("الرجاء تسجيل الدخول أولاً | Please log in first.")
        return

    history_data = db.load_user_history(st.session_state.user_id)

    if history_data is None or (
        isinstance(history_data, list) and len(history_data) == 0
    ):
        st.info("لا يوجد سجل للعرض | No history available.")
        return

    if isinstance(history_data, list):
        df = pd.DataFrame(history_data)
    else:
        df = history_data

    if df.empty:
        st.info("لا يوجد سجل للعرض | No history available.")
        return

    required_columns = [
        "timestamp",
        "topic",
        "original_text",
        "corrected_text",
        "total_errors",
        "error_rate",
    ]
    if not all(col in df.columns for col in required_columns):
        st.error("خطأ في تنسيق البيانات | Data format error.")
        return

    display_df = df[required_columns].copy()

    display_df.columns = [
        "التاريخ | Date",
        "الموضوع | Topic",
        "النص الأصلي | Original Text",
        "النص المصحح | Corrected Text",
        "إجمالي الأخطاء | Total Errors",
        "معدل الخطأ (%) | Error Rate (%)",
    ]

    if "معدل الخطأ (%) | Error Rate (%)" in display_df.columns:
        display_df["معدل الخطأ (%) | Error Rate (%)"] = display_df[
            "معدل الخطأ (%) | Error Rate (%)"
        ].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "0.00")

    st.dataframe(
        display_df.tail(10).sort_index(ascending=False),
        width="stretch",
        hide_index=True,
    )


def main():
    if not DB_PATH.exists():
        db.init_db()

    if st.session_state.logged_in:
        params = st.query_params
        if params.get("page") == "change_password":
            st.session_state.current_page = "change_password"
            st.query_params.clear()

        elif params.get("logout") == "true":
            st.session_state.logged_in = False
            st.session_state.username = None
            st.session_state.user_id = None
            st.session_state.current_page = "login"
            st.session_state.current_topic = None
            st.query_params.clear()
            st.rerun()

        st.sidebar.title("Navigation | التنقل")

        st.sidebar.markdown(
            "<div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;'>",
            unsafe_allow_html=True,
        )
        if st.sidebar.button(
            " Main Page | الصفحة الرئيسية ",
            key="main_page_btn",
            width="stretch",
        ):
            st.session_state.current_page = "main"
            st.rerun()
        st.sidebar.markdown("</div>", unsafe_allow_html=True)

        st.sidebar.markdown(
            "<hr style='margin: 10px 0;'>",
            unsafe_allow_html=True
        )

        # Button to get new random topic
        if st.sidebar.button(
            "🎲 موضوع جديد | New Random Topic",
            key="new_topic_btn",
            width="stretch",
        ):
            st.session_state.current_topic = get_random_topic(st.session_state.level)
            if st.session_state.current_page != "main":
                st.session_state.current_page = "main"
            st.rerun()
        
        st.sidebar.markdown(
            "<hr style='margin: 10px 0;'>",
            unsafe_allow_html=True
        )

        st.sidebar.markdown(
            "<div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;'>",
            unsafe_allow_html=True,
        )
        if st.sidebar.button(
            " User Performance Dashboard | لوحة أداء المستخدم",
            key="performance_btn",
            width="stretch",
        ):
            st.session_state.current_page = "analytics"
            st.rerun()
        st.sidebar.markdown("</div>", unsafe_allow_html=True)

        st.sidebar.markdown(
            "<div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;'>",
            unsafe_allow_html=True,
        )
        if st.sidebar.button(
            " History | السجل ",
            key="history_btn",
            width="stretch",
        ):
            st.session_state.current_page = "history"
            st.rerun()
        st.sidebar.markdown("</div>", unsafe_allow_html=True)

        st.sidebar.markdown(
            "<div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;'>",
            unsafe_allow_html=True,
        )
        if st.sidebar.button(
            " About | عن",
            key="about_btn",
            width="stretch",
        ):
            st.session_state.current_page = "about"
            st.rerun()
        st.sidebar.markdown("</div>", unsafe_allow_html=True)

        st.sidebar.markdown(
            "<div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;'>",
            unsafe_allow_html=True,
        )
        if st.sidebar.button(
            " Help | مساعدة",
            key="help_btn",
            width="stretch",
        ):
            st.session_state.current_page = "help"
            st.rerun()
        st.sidebar.markdown("</div>", unsafe_allow_html=True)

        st.sidebar.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
        
        st.sidebar.markdown(
            '<a href="?page=change_password" style="text-decoration:none; color:#ffffff;" target="_self"> Change Password</a>',
            unsafe_allow_html=True
        )

        st.sidebar.markdown(
            '<a href="?logout=true" style="text-decoration:none; color:#ff4b4b;" target="_self"> Logout</a>',
            unsafe_allow_html=True
        )

    if st.session_state.current_page == "login":
        show_login_page()
    elif st.session_state.current_page == "main" and st.session_state.logged_in:
        show_main_page()
    elif st.session_state.current_page == "analytics" and st.session_state.logged_in:
        show_analytics_page()
    elif st.session_state.current_page == "history" and st.session_state.logged_in:
        show_history_page()
    elif st.session_state.current_page == "about" and st.session_state.logged_in:
        show_about_page()
    elif st.session_state.current_page == "help" and st.session_state.logged_in:
        show_help_page()
    elif st.session_state.current_page == "change_password":
        show_change_password_page()
        


if __name__ == "__main__":
    main()
