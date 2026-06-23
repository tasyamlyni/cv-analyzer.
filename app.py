"""
app.py
=======
CV Analyzer & Job Matcher — UAS NLP
Mengintegrasikan LangChain + LangGraph + LangSmith.
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.cv_pipeline import load_cv_text
from src.graph_workflow import build_cv_graph, run_cv_graph

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CV Analyzer — UAS NLP",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — Tema "Zine Lab Report"
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root{
    --paper: #FAFAF7;
    --ink: #15161B;
    --pink: #FF2E63;
    --pink-soft: #FFD9E4;
    --cyan: #00B8E6;
    --cyan-soft: #CFF3FF;
    --yellow: #FFD23F;
    --yellow-soft: #FFF3CC;
    --green: #2FBF71;
    --green-soft: #D3F7E2;
    --text-sub: #3A3C46;
}

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; color: var(--ink); }
.stApp { background-color: var(--paper); }
.main .block-container{ background: var(--paper); }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }

/* ---------- Hero ---------- */
.eyebrow-tag{
    display: inline-block;
    font-family:'JetBrains Mono', monospace; font-weight: 700; font-size: 0.72rem;
    letter-spacing: 0.08em; text-transform: uppercase;
    background: var(--yellow); color: var(--ink);
    border: 2.5px solid var(--ink); border-radius: 6px;
    padding: 5px 13px; transform: rotate(-2deg);
    box-shadow: 3px 3px 0 var(--ink);
    margin-bottom: 1.2rem;
}
.hero-title{
    font-family: 'Bebas Neue', sans-serif; font-weight: 400; font-size: 3.6rem;
    line-height: 0.96; color: var(--ink); text-transform: uppercase;
    letter-spacing: 0.01em; margin: 0 0 1.1rem 0;
}
.hl{ background: var(--pink); color: var(--paper); padding: 0 10px; display: inline-block; transform: rotate(-1deg); }
.hero-sub{ font-family:'Space Grotesk', sans-serif; font-size: 1.05rem; color: var(--text-sub); max-width: 560px; font-weight: 500; }

/* ---------- Flow divider ---------- */
.flow-divider{
    display: flex; align-items: center; gap: 12px; margin: 2.4rem 0 1.1rem;
    font-family:'JetBrains Mono', monospace; font-weight: 700; font-size: 0.74rem;
    letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink);
}
.flow-divider::before, .flow-divider::after{ content:""; flex:1; height: 2.5px; background: var(--ink); }

/* ---------- Pipeline diagram ---------- */
.pipeline-row{ display: flex; align-items: stretch; gap: 10px; overflow-x: auto; padding: 0.6rem 0.2rem 1rem; flex-wrap: wrap; }
.pl-node{
    flex: 1; min-width: 150px;
    border: 2.5px solid var(--ink); border-radius: 10px; padding: 1.15rem 1rem;
    box-shadow: 5px 5px 0 var(--ink);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.pl-node:hover{ transform: rotate(0deg) translate(-2px,-2px) !important; box-shadow: 7px 7px 0 var(--ink); }
.pl-node.c1{ background: var(--pink-soft); transform: rotate(-1.5deg); }
.pl-node.c2{ background: var(--cyan-soft); transform: rotate(1deg); }
.pl-node.c3{ background: var(--yellow-soft); transform: rotate(-1deg); }
.pl-node.c4{ background: var(--green-soft); transform: rotate(1.5deg); }
.pl-num{ font-family:'JetBrains Mono', monospace; font-weight: 700; font-size: 0.7rem; color: var(--ink); opacity: 0.55; }
.pl-icon{ font-size: 1.7rem; margin: 0.35rem 0; }
.pl-label{ font-family:'Space Grotesk', sans-serif; font-weight: 700; font-size: 0.96rem; color: var(--ink); text-transform: uppercase; }
.pl-tag{ font-family:'JetBrains Mono', monospace; font-weight: 700; font-size: 0.66rem; margin-top: 5px; }
.pl-desc{ font-family:'Space Grotesk', sans-serif; font-size: 0.75rem; color: var(--text-sub); margin-top: 6px; font-weight: 500; line-height: 1.35; }
.pl-footer{
    margin-top: 0.4rem; font-family:'JetBrains Mono', monospace; font-weight: 600; font-size: 0.78rem;
    color: var(--ink); text-align: center; border-top: 2.5px dashed var(--ink); padding-top: 0.9rem;
}
.pl-footer b{ background: var(--cyan); padding: 1px 9px; border-radius: 4px; border: 2px solid var(--ink); }

/* ---------- Section title ---------- */
.section-title{ font-family:'Bebas Neue', sans-serif; font-size: 2.1rem; color: var(--ink); text-transform: uppercase; margin: 0.3rem 0 1rem; }

/* ---------- Empty state ---------- */
.empty-state{ border: 2.5px dashed var(--ink); border-radius: 14px; padding: 2.6rem 1.5rem; text-align: center; background: var(--yellow-soft); }
.empty-icon{ font-size: 2.2rem; margin-bottom: 0.6rem; }
.empty-title{ font-family:'Bebas Neue', sans-serif; font-size: 1.7rem; color: var(--ink); text-transform: uppercase; }
.empty-sub{ font-family:'Space Grotesk', sans-serif; font-size: 0.92rem; color: var(--text-sub); font-weight: 500; }

/* ---------- Profile card ---------- */
.profile-card{
    border: 2.5px solid var(--ink); border-radius: 14px; padding: 1.3rem 1.5rem;
    background: var(--paper); box-shadow: 4px 4px 0 var(--ink); margin-bottom: 1.3rem;
}
.profile-name{ font-family:'Bebas Neue', sans-serif; font-size: 1.7rem; text-transform: uppercase; }
.profile-meta{ font-family:'JetBrains Mono', monospace; font-size: 0.78rem; color: var(--text-sub); margin-top: 4px; line-height: 1.6; }
.skill-chip{
    display: inline-block; background: var(--cyan-soft); border: 2px solid var(--ink); border-radius: 6px;
    padding: 3px 11px; margin: 5px 6px 0 0; font-family:'JetBrains Mono', monospace; font-size: 0.74rem; font-weight: 600;
}

/* ---------- Score badge ---------- */
.score-wrap{ display: flex; align-items: center; gap: 1.4rem; margin-bottom: 1.4rem; flex-wrap: wrap; }
.score-badge{
    width: 112px; height: 112px; border-radius: 50%; border: 3px solid var(--ink);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    box-shadow: 5px 5px 0 var(--ink); flex-shrink: 0;
}
.score-badge.low{ background: var(--pink-soft); }
.score-badge.mid{ background: var(--yellow-soft); }
.score-badge.high{ background: var(--green-soft); }
.score-num{ font-family:'Bebas Neue', sans-serif; font-size: 2.3rem; line-height: 1; color: var(--ink); }
.score-label{ font-family:'JetBrains Mono', monospace; font-size: 0.62rem; text-transform: uppercase; color: var(--ink); margin-top: 2px; }
.path-badge{
    display: inline-block; font-family:'JetBrains Mono', monospace; font-weight: 700; font-size: 0.74rem;
    text-transform: uppercase; padding: 6px 14px; border: 2.5px solid var(--ink); border-radius: 8px;
}
.path-badge.deep{ background: var(--pink); color: var(--paper); }
.path-badge.quick{ background: var(--cyan); color: var(--ink); }

/* ---------- Strength/weakness ---------- */
.sw-grid{ display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.4rem; }
.sw-card{ flex: 1; min-width: 240px; border: 2.5px solid var(--ink); border-radius: 12px; padding: 1.1rem 1.3rem; box-shadow: 4px 4px 0 var(--ink); }
.sw-card.strength{ background: var(--green-soft); }
.sw-card.weakness{ background: var(--pink-soft); }
.sw-title{ font-family:'Bebas Neue', sans-serif; font-size: 1.15rem; text-transform: uppercase; margin-bottom: 0.5rem; }
.sw-item{ font-family:'Space Grotesk', sans-serif; font-size: 0.86rem; margin-bottom: 5px; font-weight: 500; }

/* ---------- Suggestions ---------- */
.suggestion-card{
    border: 2.5px solid var(--ink); border-left: 7px solid var(--yellow); border-radius: 4px 14px 14px 4px;
    padding: 1.2rem 1.4rem; background: var(--paper); box-shadow: 4px 4px 0 var(--ink); margin-bottom: 1.4rem;
}
.suggestion-item{ display: flex; gap: 10px; padding: 6px 0; font-family:'Space Grotesk', sans-serif; font-weight: 500; font-size: 0.9rem; }
.sugg-num{ font-family:'JetBrains Mono', monospace; font-weight: 700; color: var(--pink); flex-shrink: 0; }

/* ---------- Job matches ---------- */
.job-grid{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.9rem; margin-bottom: 1rem; }
.job-card{
    border: 2.5px solid var(--ink); border-radius: 12px; padding: 1.1rem 1.2rem; box-shadow: 4px 4px 0 var(--ink);
    background: var(--paper); transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.job-card:hover{ transform: translate(-2px,-2px); box-shadow: 6px 6px 0 var(--ink); }
.job-role{ font-family:'Bebas Neue', sans-serif; font-size: 1.18rem; text-transform: uppercase; }
.job-percent{ font-family:'JetBrains Mono', monospace; font-weight: 700; font-size: 0.85rem; color: var(--pink); margin-top: 2px; }
.job-reason{ font-family:'Space Grotesk', sans-serif; font-size: 0.78rem; color: var(--text-sub); margin-top: 6px; font-weight: 500; }

/* ---------- Trace ---------- */
.trace-wrap{ margin-top: 0.6rem; padding: 0.2rem; }
.trace-item{ display: flex; align-items: flex-start; gap: 10px; padding: 5px 0; }
.trace-dot{ width: 8px; height: 8px; border-radius: 2px; background: var(--cyan); border: 1.5px solid var(--ink); margin-top: 5px; flex-shrink: 0; }
.trace-text{ font-family:'JetBrains Mono', monospace; font-weight: 500; font-size: 0.78rem; color: var(--text-sub); }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"]{ background: var(--ink); border-right: 4px solid var(--pink); }
section[data-testid="stSidebar"] *{ color: var(--paper) !important; }
.side-label{
    font-family:'JetBrains Mono', monospace; font-weight: 700; font-size: 0.72rem; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--yellow) !important; margin: 1.3rem 0 0.6rem;
}
section[data-testid="stSidebar"] hr{ border-color: #33343C; margin: 1rem 0; }

/* ---------- Widget restyle ---------- */
.stButton > button{
    background: var(--yellow); color: var(--ink) !important; border: 2.5px solid var(--ink);
    border-radius: 8px; font-weight: 700; font-family:'Space Grotesk', sans-serif;
    box-shadow: 4px 4px 0 var(--ink); transition: all 0.1s ease;
}
.stButton > button:hover{ background: var(--pink); color: var(--paper) !important; }
.stButton > button:active{ transform: translate(3px,3px); box-shadow: 0 0 0 var(--ink); }
.stChatInput textarea, .stTextInput input, .stTextArea textarea{
    background: var(--paper) !important; border: 2.5px solid var(--ink) !important;
    color: var(--ink) !important; border-radius: 8px !important; font-family:'Space Grotesk', sans-serif !important;
}
[data-testid="stFileUploaderDropzone"]{ background: var(--paper) !important; border: 2.5px dashed var(--ink) !important; border-radius: 10px; }
[data-testid="stFileUploaderDropzone"] *{ color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"] button{
    background: var(--yellow) !important; color: var(--ink) !important;
    border: 2px solid var(--ink) !important; border-radius: 6px !important; font-weight: 700 !important;
}
[data-testid="stFileUploaderFile"]{ background: var(--paper) !important; border: 2px solid var(--ink) !important; border-radius: 8px !important; }
[data-testid="stFileUploaderFile"] *{ color: var(--ink) !important; }
[data-testid="stMetricValue"]{ font-family:'JetBrains Mono', monospace; }
[data-testid="stExpander"]{ background: var(--paper) !important; border: 2.5px solid var(--ink) !important; border-radius: 10px !important; box-shadow: 4px 4px 0 var(--ink); margin-bottom: 0.5rem; }
[data-testid="stExpander"] summary{ background: var(--paper) !important; color: var(--ink) !important; font-weight: 700 !important; border-radius: 8px !important; }
[data-testid="stExpander"] summary *{ color: var(--ink) !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"]{ background: var(--paper) !important; color: var(--ink) !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] *{ color: var(--ink) !important; }
.stAlert{ border-radius: 8px; border: 2px solid var(--ink) !important; }
.stAlert *{ color: var(--ink) !important; }
[data-testid="stTabs"] button{ font-family:'Space Grotesk', sans-serif !important; font-weight: 700 !important; color: var(--paper) !important; }
section[data-testid="stSidebar"] [data-testid="stTabs"] [aria-selected="true"]{ border-bottom: 3px solid var(--yellow) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────
for key, default in [
    ("cv_graph", None), ("result", None), ("analyzed", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="side-label">⚙ Konfigurasi Kunci</div>', unsafe_allow_html=True)
    groq_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...",
                              value=os.getenv("GROQ_API_KEY", ""),
                              help="Daftar gratis di https://console.groq.com")
    langsmith_key = st.text_input("LangSmith API Key", type="password", placeholder="lsv2_...",
                                   value=os.getenv("LANGCHAIN_API_KEY", ""),
                                   help="Daftar gratis di https://smith.langchain.com")
    langsmith_project = st.text_input("LangSmith Project",
                                       value=os.getenv("LANGCHAIN_PROJECT", "cv-analyzer-uas-nlp"))

    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
    if langsmith_key:
        os.environ["LANGCHAIN_API_KEY"] = langsmith_key
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
    if langsmith_project:
        os.environ["LANGCHAIN_PROJECT"] = langsmith_project

    st.markdown('<div class="side-label">📄 Input CV</div>', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["Upload PDF", "Paste Teks"])

    cv_text_input = None
    with tab1:
        uploaded_file = st.file_uploader("Upload CV (PDF)", type=["pdf"], label_visibility="collapsed")
        if uploaded_file:
            cv_text_input = ("file", uploaded_file)
    with tab2:
        pasted_text = st.text_area("Paste teks CV", height=150, label_visibility="collapsed",
                                    placeholder="Tempel isi CV kamu di sini...")
        if pasted_text and pasted_text.strip():
            cv_text_input = ("text", pasted_text)

    analyze_btn = st.button("⚡ Analisis CV", use_container_width=True, type="primary")

    if analyze_btn:
        if not groq_key:
            st.error("❌ Masukkan Groq API Key terlebih dahulu!")
        elif not cv_text_input:
            st.error("❌ Upload PDF atau paste teks CV dahulu!")
        else:
            with st.spinner("⏳ Menganalisis CV..."):
                try:
                    if cv_text_input[0] == "file":
                        f = cv_text_input[1]
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(f.read())
                            tmp_path = tmp.name
                        cv_text = load_cv_text(tmp_path)
                        os.unlink(tmp_path)
                    else:
                        cv_text = cv_text_input[1]

                    cv_graph = build_cv_graph()
                    result = run_cv_graph(cv_graph, cv_text)

                    st.session_state.cv_graph = cv_graph
                    st.session_state.result = result
                    st.session_state.analyzed = True

                    st.success("✅ Analisis selesai!")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

    st.divider()
    st.caption("UAS NLP · LangChain + LangGraph + LangSmith")


# ─────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────
st.markdown("""
<div class="eyebrow-tag">UAS NLP · AGENTIC PIPELINE</div>
<p class="hero-title">Cek CV-mu.<br>Temukan <span class="hl">pekerjaan</span> yang pas.</p>
<p class="hero-sub">Upload CV-mu, sistem akan menilai kualitasnya, kasih saran perbaikan yang spesifik, lalu mencocokkan ke posisi pekerjaan yang sesuai — dibangun dengan LangChain, LangGraph, dan LangSmith.</p>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Pipeline Diagram
# ─────────────────────────────────────────────
st.markdown('<div class="flow-divider">Alur Pemrosesan</div>', unsafe_allow_html=True)

st.markdown("""
<div class="pipeline-row">
    <div class="pl-node c1">
      <div class="pl-num">01</div>
      <div class="pl-icon">📋</div>
      <div class="pl-label">Parse</div>
      <div class="pl-tag">LangChain</div>
      <div class="pl-desc">ekstrak nama, skill, pengalaman</div>
    </div>
    <div class="pl-node c2">
      <div class="pl-num">02</div>
      <div class="pl-icon">📊</div>
      <div class="pl-label">Analyze</div>
      <div class="pl-tag">LangGraph</div>
      <div class="pl-desc">skor 0-100 + kekuatan/kelemahan</div>
    </div>
    <div class="pl-node c3">
      <div class="pl-num">03</div>
      <div class="pl-icon">🔀</div>
      <div class="pl-label">Feedback</div>
      <div class="pl-tag">LangGraph · cabang</div>
      <div class="pl-desc">skor&lt;65 → deep, skor≥65 → quick</div>
    </div>
    <div class="pl-node c4">
      <div class="pl-num">04</div>
      <div class="pl-icon">🎯</div>
      <div class="pl-label">Match Jobs</div>
      <div class="pl-tag">LangGraph</div>
      <div class="pl-desc">sarankan posisi yang cocok</div>
    </div>
</div>
<div class="pl-footer"><b>LangSmith</b> &nbsp;melacak setiap langkah 01–04 secara otomatis ke dashboard</div>
""", unsafe_allow_html=True)

with st.expander("Detail tiap tahap pipeline"):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
**🔗 LangChain**
- PyPDFLoader
- ChatPromptTemplate
- Groq LLM (LCEL chain)
- StrOutputParser
- JSON parsing & cleaning
        """)
    with col2:
        st.markdown("""
**🕸️ LangGraph**
- StateGraph: CVState
- Node: parse, analyze
- Node: deep_feedback / quick_polish
- Conditional edge (skor)
- Node: match_jobs
        """)
    with col3:
        st.markdown("""
**🔭 LangSmith**
- Auto tracing semua chain
- Monitor tiap LLM call
- Debug step-by-step
- Logging runs
- Dashboard monitoring
        """)

# ─────────────────────────────────────────────
# Hasil Analisis
# ─────────────────────────────────────────────
st.markdown('<p class="section-title">📑 Hasil Analisis</p>', unsafe_allow_html=True)

if not st.session_state.analyzed:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">📄</div>
        <div class="empty-title">Belum Ada CV Dianalisis</div>
        <div class="empty-sub">Upload atau paste CV dari sidebar kiri, lalu klik "Analisis CV".</div>
    </div>
    """, unsafe_allow_html=True)
else:
    r = st.session_state.result

    # Profile card
    skills_html = "".join(f'<span class="skill-chip">{s}</span>' for s in r.get("skills", []))
    st.markdown(f"""
    <div class="profile-card">
        <div class="profile-name">{r.get('nama', 'Tidak terdeteksi')}</div>
        <div class="profile-meta">
            🎓 {r.get('pendidikan', '-')}<br>
            💼 ~{r.get('pengalaman_tahun', 0)} tahun pengalaman — {r.get('ringkasan_pengalaman', '-')}
        </div>
        <div style="margin-top:10px;">{skills_html}</div>
    </div>
    """, unsafe_allow_html=True)

    # Score + path badge
    skor = r.get("skor", 50)
    score_class = "low" if skor < 50 else ("mid" if skor < 65 else "high")
    path = r.get("feedback_path", "quick")
    path_label = "🔧 JALUR: DEEP FEEDBACK" if path == "deep" else "✨ JALUR: QUICK POLISH"
    path_class = "deep" if path == "deep" else "quick"

    st.markdown(f"""
    <div class="score-wrap">
        <div class="score-badge {score_class}">
            <div class="score-num">{skor}</div>
            <div class="score-label">/ 100</div>
        </div>
        <div>
            <div class="path-badge {path_class}">{path_label}</div>
            <p style="font-family:'Space Grotesk'; font-size:0.85rem; color:var(--text-sub); margin-top:8px; max-width:380px;">
                LangGraph otomatis memilih jalur ini berdasarkan skor kualitas CV di node <b>analyze</b>.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Strength / Weakness
    strength_html = "".join(f'<div class="sw-item">✓ {k}</div>' for k in r.get("kekuatan", [])) or '<div class="sw-item">Tidak ada data</div>'
    weakness_html = "".join(f'<div class="sw-item">✗ {k}</div>' for k in r.get("kelemahan", [])) or '<div class="sw-item">Tidak ada data</div>'
    st.markdown(f"""
    <div class="sw-grid">
        <div class="sw-card strength">
            <div class="sw-title">Kekuatan</div>
            {strength_html}
        </div>
        <div class="sw-card weakness">
            <div class="sw-title">Kelemahan</div>
            {weakness_html}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Suggestions
    saran_list = r.get("saran", [])
    saran_html = "".join(
        f'<div class="suggestion-item"><span class="sugg-num">{i+1}.</span><span>{s}</span></div>'
        for i, s in enumerate(saran_list)
    ) or '<div class="suggestion-item">Tidak ada saran tambahan.</div>'
    st.markdown(f'<div class="suggestion-card">{saran_html}</div>', unsafe_allow_html=True)

    # Job matches
    st.markdown('<p class="section-title" style="font-size:1.6rem;">🎯 Posisi yang Cocok</p>', unsafe_allow_html=True)
    matches = r.get("job_matches", [])
    if matches:
        job_cards = "".join(f"""
        <div class="job-card">
            <div class="job-role">{m.get('posisi', '-')}</div>
            <div class="job-percent">{m.get('persen_cocok', 0)}% cocok</div>
            <div class="job-reason">{m.get('alasan', '')}</div>
        </div>
        """ for m in matches)
        st.markdown(f'<div class="job-grid">{job_cards}</div>', unsafe_allow_html=True)
    else:
        st.info("Tidak ada rekomendasi posisi yang ditemukan.")

    # Trace LangGraph
    with st.expander("🔍 Lihat proses LangGraph"):
        steps = r.get("steps", [])
        trace_html = '<div class="trace-wrap">' + "".join(
            f'<div class="trace-item"><div class="trace-dot"></div><div class="trace-text">{s}</div></div>'
            for s in steps
        ) + '</div>'
        st.markdown(trace_html, unsafe_allow_html=True)

    if os.getenv("LANGCHAIN_TRACING_V2") == "true":
        st.caption(f"✅ Run ini sudah di-trace ke LangSmith project: `{os.getenv('LANGCHAIN_PROJECT')}`")
