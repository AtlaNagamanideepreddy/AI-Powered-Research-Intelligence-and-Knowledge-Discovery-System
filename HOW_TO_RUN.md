# Complete Step-by-Step Guide: How to Run This App on Your Computer

This guide walks you through everything from scratch—installing prerequisites, setting up Python, adding your API keys, running the app, using every feature, running tests, and troubleshooting common issues.

---

## 1. Prerequisites (What You Need Installed)

Before starting, make sure your computer has:

1. **Python 3.11** (recommended)
   - Download from [python.org](https://www.python.org/downloads/) if not installed.
   - During Windows installation, tick **"Add python.exe to PATH"**.
   - Check in PowerShell / Terminal:
     ```powershell
     py -3.11 --version
     ```
2. **Git**
   - Download from [git-scm.com](https://git-scm.com/) if not installed.
   - Check:
     ```powershell
     git --version
     ```
3. **Internet connection** (for installing packages once, searching online papers, and calling Gemini).

---

## 2. Get the Project on Your Computer

If you are cloning from GitHub:

```powershell
git clone https://github.com/AtlaNagamanideepreddy/AI-Powered-Research-Intelligence-and-Knowledge-Discovery-System.git
cd AI-Powered-Research-Intelligence-and-Knowledge-Discovery-System
```

If you already have the folder on your computer, open **PowerShell** (or **VS Code Terminal**) inside that folder.

---

## 3. Create a Virtual Environment & Install Packages

1. **Create a Python 3.11 virtual environment (`.venv`):**
   ```powershell
   py -3.11 -m venv .venv
   ```
   *(On macOS/Linux: `python3.11 -m venv .venv`)*

2. **Activate the virtual environment:**
   - **Windows PowerShell:**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
     *(If PowerShell blocks activation scripts, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use `.\.venv\Scripts\python.exe` directly without activating.)*
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

3. **Install all required libraries:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Note: This downloads `torch`, `sentence-transformers`, `PyMuPDF`, `streamlit`, `faiss-cpu`, etc., so it can take a few minutes on the first run.)*

---

## 4. Add Your API Keys (`.env` File)

API keys are **never** stored in the code—they live only in a local `.env` file (which is ignored by Git).

1. **Copy `.env.example` to `.env`:**
   ```powershell
   Copy-Item .env.example .env
   ```
   *(On macOS/Linux: `cp .env.example .env`)*

2. **Open `.env` in any text editor** and paste your keys after `=`:
   ```env
   GEMINI_API_KEY=paste_your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   OPENALEX_API_KEY=
   SEMANTIC_SCHOLAR_API_KEY=
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   ```
   - **`GEMINI_API_KEY` (Required for AI features):** Needed for extraction, Ask AI, table QA, connection explanations, and research directions. Get a free key from [Google AI Studio](https://aistudio.google.com/).
   - **`OPENALEX_API_KEY` (Optional):** Increases OpenAlex search rate limits.
   - **`SEMANTIC_SCHOLAR_API_KEY` (Optional):** Prevents `429` shared-pool throttling on Semantic Scholar search.
   - **`DEMO_MODE=1` (Optional):** Add this line if you want to run offline using only previously cached SQLite data.

---

## 5. Launch the Web Application

Run Streamlit from the project root folder:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Your browser will open automatically at **`http://localhost:8501`**.
*(To stop the app at any time, press `Ctrl + C` in the terminal.)*

---

## 6. How to Use the App (End-to-End Workflow)

1. **Home:**
   - View live counts of saved papers, knowledge nodes, research directions, and extracted papers.
   - Use the top search bar, Quick Actions, or the bottom AI Research Assistant bar to jump directly to any workflow.
2. **Add Papers (Two Separate Sections):**
   - **My uploads:** Drag and drop one or more local PDFs (max 25 MB each), edit titles if needed, and click **Add uploaded PDF(s)**. Duplicates are automatically blocked by SHA-256 hash.
   - **Find online:** Enter a research topic (e.g., `retrieval augmented generation`), choose results per source, and click **Search** (queries OpenAlex, Semantic Scholar, and arXiv). Click **Add to library** on the papers you want.
3. **Library (Select & Analyse):**
   - Toggle the **`My uploads | Online papers | Both`** switch at the top.
   - Tick **Select for analysis** on up to **20** papers.
   - Click **Analyse selected** — this automatically downloads open-access PDFs, extracts text page-by-page with section headings, chunks the text, computes embeddings, runs Gemini structured extraction, and verifies every quote against its source page.
   - Tick **Re-extract existing** if you want to re-run extraction on already-analysed papers.
4. **Compare:**
   - View the side-by-side table (`Objective`, `Method`, `Dataset`, `Metrics`, `Results`, `Limitations`, `Future work`).
   - Expand **Choose what to analyse (papers & sections)** to scope analysis to specific papers or sections (`Method`, `Dataset`, `Results`, `Limitations`, etc.).
   - Inspect or edit any field (edits preserve the original extracted value and mark it `[edited]`).
   - Use **Ask about the table** or **Explain connections** (with `[paper, section, page]` citations), and export to **CSV** or **Excel (.xlsx with Evidence sheet)**.
5. **Ask:**
   - Ask questions strictly scoped to your selected papers and ticked sections.
   - Every sentence is grounded with `[paper, page]` citations and expandable source chunks. Off-topic or unsupported questions return **`Not found in the selected papers`**.
6. **Graph:**
   - Explore the interactive **Knowledge Graph** (`Paper`, `Author`, `Topic`, `Method`, `Dataset`).
   - Read the **How Papers Are Related** table to see exact shared methods, datasets, authors, or topics between papers, inspect edge evidence, edit `data/aliases.json`, or export edges to CSV.
7. **Directions:**
   - Generate evidence-linked research direction suggestions clustered from verified `limitations` and `future_work` quotes, and export them to Markdown.

---

## 7. Running Automated Tests (Offline)

The test suite uses generated PDFs and `FakeClient` (it never calls real external APIs or spends quota):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 8. Running the Search CLI & Manual Evaluation (Optional)

- **Command-line paper search:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.services.search "retrieval augmented generation"
  ```
- **Manual evaluation:**
  1. Fill in `eval/gold.csv` and `eval/questions.csv`.
  2. Prepare unmarked review sheets:
     ```powershell
     .\.venv\Scripts\python.exe -m eval.run_eval --prepare
     ```
  3. Fill in the `mark` column (`1`/`0` or `yes`/`no`) in `eval/sheets/*.csv`, then generate `eval/report.md`:
     ```powershell
     .\.venv\Scripts\python.exe -m eval.run_eval --score
     ```

---

## 9. Troubleshooting

- **`Missing GEMINI_API_KEY in .env`:** Make sure `.env` exists in the project root (not `.env.txt`), has `GEMINI_API_KEY=your_key`, and restart Streamlit.
- **Only some papers show results in Ask / Compare:** Check **Library**—papers marked `Pending analysis` or `metadata_only` with `0` chunks haven't been analysed yet. Select them and click **Analyse selected**.
- **HTTP `429` / Quota Exceeded:** Wait a minute and retry, or add `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` in `.env`.
- **Scanned PDFs (Tesseract OCR):** The app automatically runs Tesseract OCR via PyMuPDF when a PDF has no embedded text layer.
  - On **Streamlit Community Cloud**, `packages.txt` installs `tesseract-ocr` automatically.
  - On **Windows** locally, if Tesseract is not installed yet, install it once with:
    ```powershell
    winget install UB-Mannheim.TesseractOCR
    ```
    (Default install path `C:\Program Files\Tesseract-OCR\tessdata` is detected automatically.)
- **Port already in use:** Run Streamlit on another port:
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py --server.port 8502
  ```

---

## 10. Deploying to Streamlit Community Cloud

1. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with your GitHub account.
2. Click **Create app** → **Yup, I have an app**.
3. Fill in the deployment details:
   - **Repository:** `AtlaNagamanideepreddy/AI-Powered-Research-Intelligence-and-Knowledge-Discovery-System`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings**:
   - Set **Python version** to **`3.11`**.
   - In **Secrets**, paste your keys in TOML format:
     ```toml
     GEMINI_API_KEY = "your_gemini_api_key_here"
     GEMINI_MODEL = "gemini-2.5-flash"
     OPENALEX_API_KEY = ""
     SEMANTIC_SCHOLAR_API_KEY = ""
     EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
     ```
5. Click **Deploy!** Streamlit Cloud will install `requirements.txt` and launch your live app URL.
   *(Note: Streamlit Community Cloud uses ephemeral disk storage, so uploaded PDFs and SQLite changes reset when the cloud container sleeps or redeploys.)*

