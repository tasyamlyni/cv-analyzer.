"""
graph_workflow.py
==================
Komponen LangGraph untuk CV Analyzer.

Flow:
  parse -> analyze -> [conditional] -> deep_feedback / quick_polish -> match_jobs -> END

Percabangan nyata: kalau skor CV < 65 -> deep_feedback (saran mendalam)
                    kalau skor CV >= 65 -> quick_polish (saran ringan)
"""

from typing import TypedDict, List, Annotated, Dict
import operator

from langgraph.graph import StateGraph, END

from src.cv_pipeline import (
    parse_cv, analyze_quality, deep_feedback, quick_polish, match_jobs
)


# ─────────────────────────────────────────────
# State
# ─────────────────────────────────────────────
class CVState(TypedDict):
    cv_text: str
    nama: str
    skills: List[str]
    pengalaman_tahun: int
    ringkasan_pengalaman: str
    pendidikan: str
    skor: int
    kekuatan: List[str]
    kelemahan: List[str]
    saran: List[str]
    job_matches: List[Dict]
    feedback_path: str
    steps: Annotated[List[str], operator.add]


# ─────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────
def node_parse(state: CVState) -> dict:
    data = parse_cv(state["cv_text"])
    return {
        "nama": data.get("nama", "Tidak terdeteksi"),
        "skills": data.get("skills", []),
        "pengalaman_tahun": data.get("pengalaman_tahun", 0),
        "ringkasan_pengalaman": data.get("ringkasan_pengalaman", ""),
        "pendidikan": data.get("pendidikan", ""),
        "steps": ["📋 Parse: data kandidat berhasil diekstrak"],
    }


def node_analyze(state: CVState) -> dict:
    result = analyze_quality(state["cv_text"])
    return {
        "skor": result.get("skor", 50),
        "kekuatan": result.get("kekuatan", []),
        "kelemahan": result.get("kelemahan", []),
        "steps": [f"📊 Analisis Kualitas: skor {result.get('skor', 50)}/100"],
    }


def decide_feedback_path(state: CVState) -> str:
    """Conditional edge: tentukan jalur feedback berdasarkan skor."""
    return "deep" if state.get("skor", 50) < 65 else "quick"


def node_deep_feedback(state: CVState) -> dict:
    result = deep_feedback(state["cv_text"], state.get("skor", 50), state.get("kelemahan", []))
    return {
        "saran": result.get("saran", []),
        "feedback_path": "deep",
        "steps": ["🔧 Deep Feedback: skor di bawah 65, beri saran mendalam"],
    }


def node_quick_polish(state: CVState) -> dict:
    result = quick_polish(state["cv_text"], state.get("skor", 50))
    return {
        "saran": result.get("saran", []),
        "feedback_path": "quick",
        "steps": ["✨ Quick Polish: skor sudah baik, beri saran ringan"],
    }


def node_match_jobs(state: CVState) -> dict:
    result = match_jobs(state.get("skills", []), state.get("ringkasan_pengalaman", ""))
    matches = result.get("matches", [])
    return {
        "job_matches": matches,
        "steps": [f"🎯 Job Matching: {len(matches)} posisi yang cocok ditemukan"],
    }


# ─────────────────────────────────────────────
# Build Graph
# ─────────────────────────────────────────────
def build_cv_graph():
    workflow = StateGraph(CVState)

    workflow.add_node("parse", node_parse)
    workflow.add_node("analyze", node_analyze)
    workflow.add_node("deep_feedback", node_deep_feedback)
    workflow.add_node("quick_polish", node_quick_polish)
    workflow.add_node("match_jobs", node_match_jobs)

    workflow.set_entry_point("parse")
    workflow.add_edge("parse", "analyze")
    workflow.add_conditional_edges(
        "analyze",
        decide_feedback_path,
        {"deep": "deep_feedback", "quick": "quick_polish"},
    )
    workflow.add_edge("deep_feedback", "match_jobs")
    workflow.add_edge("quick_polish", "match_jobs")
    workflow.add_edge("match_jobs", END)

    return workflow.compile()


# ─────────────────────────────────────────────
# Run Graph
# ─────────────────────────────────────────────
def run_cv_graph(app, cv_text: str) -> dict:
    initial_state = {
        "cv_text": cv_text,
        "nama": "", "skills": [], "pengalaman_tahun": 0,
        "ringkasan_pengalaman": "", "pendidikan": "",
        "skor": 0, "kekuatan": [], "kelemahan": [], "saran": [],
        "job_matches": [], "feedback_path": "", "steps": [],
    }
    return app.invoke(initial_state)
