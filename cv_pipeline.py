"""
cv_pipeline.py
================
Komponen LangChain untuk CV Analyzer & Job Matcher:
- Ekstraksi teks PDF
- LLM (Groq)
- Prompt templates: parsing, scoring, feedback, job matching
"""

import os
import json
import re
from typing import List, Dict
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


# ─────────────────────────────────────────────
# LLM: Groq
# ─────────────────────────────────────────────
def get_llm(temperature: float = 0.2):
    """Inisialisasi LLM dari Groq."""
    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=temperature,
        api_key=os.getenv("GROQ_API_KEY"),
    )


# ─────────────────────────────────────────────
# PDF Loader
# ─────────────────────────────────────────────
def load_cv_text(file_path: str) -> str:
    """Ekstrak seluruh teks dari file PDF CV menggunakan LangChain loader."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return "\n\n".join(p.page_content for p in pages)


def clean_json(raw: str) -> dict:
    """Bersihkan output LLM dari markdown code fences lalu parse jadi dict."""
    text = raw.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    try:
        return json.loads(text)
    except Exception:
        return {}


# ─────────────────────────────────────────────
# 1. Parse CV jadi data terstruktur
# ─────────────────────────────────────────────
PARSE_PROMPT = ChatPromptTemplate.from_template("""
Kamu adalah sistem ekstraksi data CV. Baca teks CV berikut dan ekstrak informasinya.

Teks CV:
{cv_text}

Kembalikan HANYA dalam format JSON valid (tanpa teks lain) dengan struktur:
{{
  "nama": "nama kandidat atau 'Tidak terdeteksi'",
  "skills": ["skill1", "skill2", "skill3"],
  "pengalaman_tahun": angka perkiraan tahun pengalaman kerja (integer),
  "ringkasan_pengalaman": "ringkasan singkat 1-2 kalimat",
  "pendidikan": "ringkasan pendidikan terakhir"
}}
""")


def parse_cv(cv_text: str) -> dict:
    """LangChain LCEL chain: prompt -> LLM -> parser, untuk ekstraksi data CV."""
    llm = get_llm(temperature=0.1)
    chain = PARSE_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({"cv_text": cv_text[:6000]})
    return clean_json(raw)


# ─────────────────────────────────────────────
# 2. Nilai kualitas CV
# ─────────────────────────────────────────────
QUALITY_PROMPT = ChatPromptTemplate.from_template("""
Kamu adalah HR profesional yang menilai kualitas CV.

Teks CV:
{cv_text}

Nilai CV ini dari skala 0-100 berdasarkan: kejelasan penulisan, penggunaan kata kerja aksi & angka
pencapaian terukur, kelengkapan informasi (kontak, pengalaman, pendidikan, skill), dan keramahan
terhadap sistem ATS (Applicant Tracking System).

Kembalikan HANYA JSON dengan struktur:
{{
  "skor": angka 0-100,
  "kekuatan": ["poin kekuatan 1", "poin kekuatan 2"],
  "kelemahan": ["poin kelemahan 1", "poin kelemahan 2"]
}}
""")


def analyze_quality(cv_text: str) -> dict:
    llm = get_llm(temperature=0.2)
    chain = QUALITY_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({"cv_text": cv_text[:6000]})
    result = clean_json(raw)
    result.setdefault("skor", 50)
    result.setdefault("kekuatan", [])
    result.setdefault("kelemahan", [])
    return result


# ─────────────────────────────────────────────
# 3a. Feedback mendalam (skor rendah)
# ─────────────────────────────────────────────
DEEP_FEEDBACK_PROMPT = ChatPromptTemplate.from_template("""
CV ini mendapat skor rendah ({skor}/100) dengan kelemahan: {kelemahan}.

Teks CV:
{cv_text}

Berikan 4-6 saran perbaikan yang SANGAT SPESIFIK dan actionable (bukan saran umum).
Fokus pada perbaikan struktural dan konten yang paling berdampak.

Kembalikan HANYA JSON: {{"saran": ["saran 1", "saran 2", "saran 3"]}}
""")


def deep_feedback(cv_text: str, skor: int, kelemahan: List[str]) -> dict:
    llm = get_llm(temperature=0.3)
    chain = DEEP_FEEDBACK_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "cv_text": cv_text[:6000],
        "skor": skor,
        "kelemahan": ", ".join(kelemahan) if kelemahan else "tidak spesifik",
    })
    result = clean_json(raw)
    result.setdefault("saran", [])
    return result


# ─────────────────────────────────────────────
# 3b. Polish ringan (skor sudah bagus)
# ─────────────────────────────────────────────
QUICK_POLISH_PROMPT = ChatPromptTemplate.from_template("""
CV ini sudah cukup baik ({skor}/100). Berikan 2-4 saran polish ringan untuk membuatnya lebih menonjol lagi.

Teks CV:
{cv_text}

Kembalikan HANYA JSON: {{"saran": ["saran 1", "saran 2"]}}
""")


def quick_polish(cv_text: str, skor: int) -> dict:
    llm = get_llm(temperature=0.3)
    chain = QUICK_POLISH_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({"cv_text": cv_text[:6000], "skor": skor})
    result = clean_json(raw)
    result.setdefault("saran", [])
    return result


# ─────────────────────────────────────────────
# 4. Job matching
# ─────────────────────────────────────────────
JOB_MATCH_PROMPT = ChatPromptTemplate.from_template("""
Berdasarkan skill berikut: {skills}
Dan pengalaman: {pengalaman}

Sarankan 4 posisi pekerjaan yang paling cocok untuk kandidat ini.

Kembalikan HANYA JSON dengan struktur:
{{
  "matches": [
    {{"posisi": "nama posisi", "persen_cocok": angka 0-100, "alasan": "alasan singkat 1 kalimat"}}
  ]
}}
""")


def match_jobs(skills: List[str], pengalaman: str) -> dict:
    llm = get_llm(temperature=0.3)
    chain = JOB_MATCH_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "skills": ", ".join(skills) if skills else "tidak terdeteksi",
        "pengalaman": pengalaman or "tidak ada data",
    })
    result = clean_json(raw)
    result.setdefault("matches", [])
    return result
