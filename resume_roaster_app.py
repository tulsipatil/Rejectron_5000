import streamlit as st
import os
from pathlib import Path
from resume_parser import parse_resume
from embeddings import build_embeddings, load_or_create_index
from rag_chat import rag_query, clear_conversation_history
from audio_handler import text_to_speech, play_audio
import base64

# Page config
st.set_page_config(
    page_title="Resume Roaster 🔥",
    page_icon="🔥",
    layout="wide"
)

# Initialize session state
if 'resume_parsed' not in st.session_state:
    st.session_state.resume_parsed = False
if 'sections' not in st.session_state:
    st.session_state.sections = {}
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'feedback_mode' not in st.session_state:
    st.session_state.feedback_mode = "Normal"
if 'voice_enabled' not in st.session_state:
    st.session_state.voice_enabled = False
if 'embeddings_ready' not in st.session_state:
    st.session_state.embeddings_ready = False
if 'job_description' not in st.session_state:
    st.session_state.job_description = ""
if 'jd_provided' not in st.session_state:
    st.session_state.jd_provided = False

# Custom CSS
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
    }
    .roast-badge {
        background: linear-gradient(90deg, #ff6b6b, #ff8787);
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .constructive-badge {
        background: linear-gradient(90deg, #51cf66, #69db7c);
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🔥 Resume Roaster Pro")
st.markdown("Upload your resume, optionally add a Job Description, and get brutally honest feedback or constructive guidance!")

# Sidebar
with st.sidebar:
    st.header("📤 Upload Resume")
    
    upload_method = st.radio("Choose input method:", ["Upload PDF", "Upload TXT", "Paste Text"])
    
    resume_input = None
    
    if upload_method == "Upload PDF":
        uploaded_file = st.file_uploader("Upload PDF Resume", type=['pdf'])
        if uploaded_file:
            temp_path = Path("temp_resume.pdf")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())
            resume_input = str(temp_path)
    
    elif upload_method == "Upload TXT":
        uploaded_file = st.file_uploader("Upload TXT Resume", type=['txt'])
        if uploaded_file:
            resume_input = uploaded_file.read().decode('utf-8')
    
    else:
        resume_input = st.text_area("Paste your resume text here:", height=300)
    
    # Job Description Section
    st.divider()
    st.subheader("📋 Job Description (Optional)")
    st.caption("Compare your resume against a specific job posting")
    
    jd_input = st.text_area(
        "Paste Job Description:",
        height=200,
        placeholder="Paste the job description here to get targeted feedback..."
    )
    
    if jd_input and jd_input.strip():
        st.session_state.job_description = jd_input
        st.session_state.jd_provided = True
        st.success("✅ JD loaded! Feedback will be tailored to this role.")
    else:
        st.session_state.jd_provided = False
    
    st.divider()
    
    if st.button("🚀 Parse Resume", type="primary"):
        if resume_input:
            with st.spinner("Parsing resume with AI..."):
                try:
                    sections, combined_text = parse_resume(resume_input)
                    st.session_state.sections = sections
                    st.session_state.combined_text = combined_text
                    st.session_state.resume_parsed = True
                    
                    # Build embeddings
                    with st.spinner("Building embeddings..."):
                        build_embeddings(sections, combined_text, st.session_state.job_description)
                        st.session_state.embeddings_ready = True
                    
                    st.success("✅ Resume parsed successfully!")
                    
                    # Cleanup
                    if upload_method == "Upload PDF" and Path("temp_resume.pdf").exists():
                        os.remove("temp_resume.pdf")
                        
                except Exception as e:
                    st.error(f"Error parsing resume: {str(e)}")
        else:
            st.warning("Please upload or paste resume content first!")
    
    if st.session_state.resume_parsed:
        st.divider()
        st.subheader("⚙️ Feedback Settings")
        
        # Feedback mode selection
        feedback_mode = st.selectbox(
            "Feedback Mode:",
            ["Normal", "🔥 Roast Mode", "💡 Constructive Mode"],
            help="Normal: Balanced | Roast: Sarcastic & blunt | Constructive: Detailed improvements"
        )
        st.session_state.feedback_mode = feedback_mode
        
        # Voice settings
        st.divider()
        st.subheader("🎤 Voice Settings")
        voice_enabled = st.checkbox(
            "Enable Voice Responses",
            value=st.session_state.voice_enabled,
            help="AI will speak responses using realistic human voice"
        )
        st.session_state.voice_enabled = voice_enabled
        
        if voice_enabled:
            st.info("🔊 Voice responses will play automatically")
        
        st.divider()
        
        # Action buttons
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            clear_conversation_history()
            st.rerun()
        
        if st.button("❌ Delete All Data"):
            st.session_state.resume_parsed = False
            st.session_state.sections = {}
            st.session_state.chat_history = []
            st.session_state.embeddings_ready = False
            st.session_state.job_description = ""
            st.session_state.jd_provided = False
            if Path("resume_index.faiss").exists():
                os.remove("resume_index.faiss")
            if Path("resume_metadata.json").exists():
                os.remove("resume_metadata.json")
            st.rerun()

# Main content
if st.session_state.resume_parsed:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📄 Parsed Resume Sections")
        
        # Show JD match status
        if st.session_state.jd_provided:
            st.info("🎯 Resume will be compared against provided Job Description")
        
        for section_name, content in st.session_state.sections.items():
            with st.expander(f"**{section_name.title()}**", expanded=False):
                st.text(content[:500] + "..." if len(content) > 500 else content)
    
    with col2:
        st.subheader("💬 Chat Interface")
        
        # Show current mode badge
        if st.session_state.feedback_mode == "🔥 Roast Mode":
            st.markdown('<div class="roast-badge">🔥 ROAST MODE ACTIVE - Brace yourself!</div>', unsafe_allow_html=True)
        elif st.session_state.feedback_mode == "💡 Constructive Mode":
            st.markdown('<div class="constructive-badge">💡 CONSTRUCTIVE MODE - Detailed guidance</div>', unsafe_allow_html=True)
        
        st.caption(f"Voice: {'🔊 Enabled' if st.session_state.voice_enabled else '🔇 Disabled'}")
        
        # Chat history display
        chat_container = st.container(height=400)
        with chat_container:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.write(message["content"])
                    
                    # Show audio player if voice is enabled and audio exists
                    if message["role"] == "assistant" and "audio" in message:
                        st.audio(message["audio"], format="audio/mp3")
        
        # Quick action buttons
        st.caption("💡 Quick Actions:")
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            if st.button("📊 Analyze Resume"):
                st.session_state.quick_prompt = "Give me a comprehensive analysis of this resume"
        
        with col_b:
            if st.button("🎯 JD Match"):
                if st.session_state.jd_provided:
                    st.session_state.quick_prompt = "How well does my resume match the job description? What's missing?"
                else:
                    st.warning("Add a Job Description first!")
        
        with col_c:
            if st.button("⚡ Quick Roast"):
                old_mode = st.session_state.feedback_mode
                st.session_state.feedback_mode = "🔥 Roast Mode"
                st.session_state.quick_prompt = "Roast my resume - be brutally honest"
        
        # Chat input
        user_input = st.chat_input("Ask a question or request feedback...")
        
        # Handle quick prompts
        if 'quick_prompt' in st.session_state:
            user_input = st.session_state.quick_prompt
            del st.session_state.quick_prompt
        
        if user_input:
            # Add user message
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input
            })
            
            # Get AI response
            with st.spinner("🤔 Thinking..."):
                try:
                    response = rag_query(
                        user_input,
                        feedback_mode=st.session_state.feedback_mode,
                        job_description=st.session_state.job_description if st.session_state.jd_provided else None
                    )
                    
                    message_data = {
                        "role": "assistant",
                        "content": response
                    }
                    
                    # Generate voice if enabled
                    if st.session_state.voice_enabled:
                        with st.spinner("🎤 Generating voice..."):
                            try:
                                audio_path = text_to_speech(response)
                                if audio_path and Path(audio_path).exists():
                                    # Read audio file and encode as base64
                                    with open(audio_path, "rb") as audio_file:
                                        audio_bytes = audio_file.read()
                                    message_data["audio"] = audio_bytes
                            except Exception as e:
                                st.warning(f"Voice generation failed: {str(e)}")
                    
                    st.session_state.chat_history.append(message_data)
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

else:
    st.info("👈 Upload your resume using the sidebar to get started!")
    
    st.markdown("""
    ### 🚀 New Features:
    
    **Feedback Modes:**
    - **Normal Mode**: Balanced, professional feedback
    - **🔥 Roast Mode**: Brutally honest, sarcastic criticism (no holds barred!)
    - **💡 Constructive Mode**: Detailed, actionable improvement suggestions
    
    **Voice Interaction:**
    - Enable voice responses for realistic human-like audio feedback
    - Perfect for hands-free resume review
    
    **Job Description Matching:**
    - Upload a JD to get targeted feedback
    - See exactly what keywords and skills you're missing
    - Get role-specific improvement suggestions
    
    ### Example Questions:
    - "Roast my resume - don't hold back!"
    - "How can I improve for a senior developer role?"
    - "What keywords am I missing for this JD?"
    - "Rate my resume from 1-10 and explain why"
    - "What would make a recruiter reject this?"
    
    ### 🔒 Privacy:
    - All processing happens locally
    - No external APIs (except voice synthesis)
    - Your data never leaves your machine
    """)