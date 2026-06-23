# ⚡ CV Analyzer & Job Matcher — UAS Natural Language Processing

> **Sistem analisis CV otomatis** menggunakan LangChain, LangGraph, dan LangSmith.
> Proyek Ujian Akhir Semester Mata Kuliah NLP.

---

## 📋 Deskripsi Proyek

CV Analyzer adalah sistem AI yang membaca CV (PDF atau teks), **menilai kualitasnya** (skor 0-100),
memberi **saran perbaikan yang spesifik**, lalu **mencocokkan kandidat ke posisi pekerjaan** yang sesuai
berdasarkan skill dan pengalaman yang terdeteksi.

### Alur Kerja Sistem (LangGraph)

```
Upload CV (PDF/Teks)
        │
        ▼
┌───────────────────┐
│  01. Parse          │ ← LangChain: ekstrak nama, skill, pengalaman, pendidikan
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  02. Analyze         │ ← LangGraph node: skor 0-100 + kekuatan/kelemahan
└───────────────────┘
        │
        ▼
   skor < 65? ──────────────┐
        │ ya                │ tidak
        ▼                   ▼
┌───────────────┐   ┌───────────────┐
│ 03a. Deep        │   │ 03b. Quick      │
│ Feedback         │   │ Polish          │
│ (saran mendalam) │   │ (saran ringan)  │
└───────────────┘   └───────────────┘
        │                   │
        └─────────┬─────────┘
                  ▼
        ┌───────────────────┐
        │  04. Match Jobs      │ ← sarankan posisi yang cocok
        └───────────────────┘
                  │
                  ▼
        [LangSmith melacak semua langkah di atas]
                  │
                  ▼
            Laporan ke User
```

Ini adalah **percabangan nyata** dalam LangGraph — sistem otomatis memilih jalur feedback yang
berbeda tergantung skor kualitas CV, bukan sekadar linear chain.

---

## 🛠️ Teknologi yang Digunakan

| Library | Versi | Fungsi |
|---|---|---|
| **LangChain** | 0.3.x | PDF loading, prompt templates, LCEL chain ke LLM |
| **LangGraph** | 0.2.x | StateGraph dengan conditional edge (percabangan feedback) |
| **LangSmith** | 0.3.x | Tracing & monitoring setiap node dan LLM call |
| Groq (gpt-oss-20b) | — | LLM untuk parsing, scoring, dan generasi saran |
| Streamlit | 1.x | Web UI |

---

## ✨ Fitur Utama

- 📄 **Upload PDF** atau **paste teks CV** langsung
- 📊 **Skor kualitas CV** (0-100) berdasarkan kejelasan, ATS-friendliness, kelengkapan
- 🔀 **Percabangan cerdas**: skor rendah → saran mendalam, skor tinggi → saran polish ringan
- 💪 **Analisis kekuatan & kelemahan** CV secara otomatis
- 🎯 **Job matching**: rekomendasi 4 posisi kerja yang sesuai skill & pengalaman
- 🔭 **LangSmith tracing**: setiap langkah pemrosesan otomatis ter-log
- 🎨 **UI custom** bergaya bold/zine, bukan template generic

---

## 📸 Screenshot

> *(Tambahkan screenshot aplikasi di sini setelah menjalankan)*

| Halaman Utama | Hasil Analisis | Job Matching |
|:---:|:---:|:---:|
| ![home](screenshots/home.png) | ![analysis](screenshots/analysis.png) | ![jobs](screenshots/jobs.png) |

---

## 🚀 Cara Menjalankan

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/cv-analyzer-uas-nlp.git
cd cv-analyzer-uas-nlp
```

### 2. Buat Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Konfigurasi API Keys

Salin `.env.example` menjadi `.env`:

```bash
cp .env.example .env
```

Isi dengan API key kamu:

```env
GROQ_API_KEY=gsk_...          # https://console.groq.com (gratis)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_...    # https://smith.langchain.com (gratis)
LANGCHAIN_PROJECT=cv-analyzer-uas-nlp
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

> 💡 API key juga bisa diisi langsung di sidebar aplikasi.

### 5. Jalankan Aplikasi

```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

---

## 📁 Struktur Proyek

```
cv-analyzer-uas-nlp/
├── app.py                  # Main Streamlit app
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── __init__.py
│   ├── cv_pipeline.py      # LangChain: loader, prompts, LLM chains
│   └── graph_workflow.py   # LangGraph: StateGraph, nodes, conditional edge
└── screenshots/
```

---

## 🔍 Penjelasan Komponen

### LangChain (`src/cv_pipeline.py`)
- **PyPDFLoader** — ekstrak teks dari file PDF CV
- **ChatPromptTemplate** — 5 prompt berbeda: parsing, scoring, deep feedback, quick polish, job matching
- **ChatGroq** — LLM `openai/gpt-oss-20b` via Groq
- **LCEL Chain** — `prompt | llm | StrOutputParser()`
- **JSON cleaning** — parsing output LLM yang robust terhadap markdown fences

### LangGraph (`src/graph_workflow.py`)
- **CVState** — TypedDict shared state antar node
- **node_parse** — ekstraksi data terstruktur dari CV
- **node_analyze** — scoring kualitas CV
- **decide_feedback_path** — conditional edge: routing berdasarkan skor (< 65 vs >= 65)
- **node_deep_feedback** / **node_quick_polish** — dua jalur feedback berbeda
- **node_match_jobs** — rekomendasi posisi kerja

### LangSmith
- Aktif otomatis saat `LANGCHAIN_TRACING_V2=true`
- Semua run (5 LLM call per analisis) ter-trace ke dashboard
- Bisa dimonitor di `https://smith.langchain.com`

---

## 📦 Requirements

- Python 3.10+
- Groq API Key (gratis)
- LangSmith API Key (gratis)
- Koneksi internet

---

## 👨‍💻 Author

**[Nama Kamu]**
NIM: [NIM Kamu]
Program Studi: [Prodi]
Mata Kuliah: Natural Language Processing
Dosen: [Nama Dosen]

---

## 📝 Lisensi

Proyek ini dibuat untuk keperluan akademik — Ujian Akhir Semester NLP.
