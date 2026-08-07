# Owlix AI — RAG Assistant (Full Fixed Build)

## Project Structure
```
owlix_project/
├── main.py              # FastAPI backend (Steps 10–12, global validation)
├── chain.py             # RAG pipeline (Steps 0–13, all fixed)
├── owlix_frontend.html  # Frontend UI — open directly in browser
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
└── chroma_db/           # Auto-created on first run (vector store)
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env — add GEMINI_API_KEY and SERPAPI_API_KEY
```

### 3. Run backend
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

### 4. Open frontend
Open `owlix_frontend.html` in your browser (Chrome recommended for full voice support).

---

## API Endpoints
| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Root health check |
| GET | `/health` | Status |
| POST | `/query` | Main RAG query endpoint |
| POST | `/tts` | Text-to-speech validation + truncation |
| DELETE | `/memory/{session_id}` | Clear session memory |

---

## What Was Fixed (vs Previous Build)

### Step 0 — Empty Input UI Validation
- Frontend now shows a toast notification: *"Please enter text or use voice input."* when the user clicks Send with an empty box. Previously it silently did nothing.

### Step 1 — Voice Input Error Messages
- If the browser doesn't support Speech Recognition: *"Voice input is not supported in this browser. Please type your query."*
- If no speech is detected: *"No speech detected. Please try again or type your query."*
- If microphone is denied: *"Microphone access denied. Please allow microphone in browser settings."*
- Any other recognition error: *"Voice input could not be processed. Please try again or type your query."*
- On successful capture: info toast confirms the transcribed text.

### Step 1 — Preprocessing Auto-Clean Fallback
- `chain.py` `preprocess_query()` now has **3 stages**:
  1. Immediate rejection of fully blank input
  2. **Auto-clean attempt** (whitespace, punctuation, filler stripping) — wrapped in try/except so if cleaning itself crashes, it falls back to the stripped raw input rather than crashing
  3. Final check: only raises `ValueError` if nothing usable remains after recovery

### Step 11 — All Response Fields Displayed
Previously the UI only showed `summary`, `key_findings`, and `conclusion`. Now shows:
- **Key Events** — important events or actions from sources
- **Contradictions** — conflicting information found across sources
- **Current Status** — latest situation based on retrieved data
- **Uncertainty** — missing information or ambiguity (including hallucination/bias warnings)

### Step 11 — Three Separate Score Panels
Previously one "Confidence" panel. Now three panels:
- **Confidence** — High/Medium/Low from the credibility framework (composite score %)
- **Relevance** — average of Precision + Recall, expressed as a percentage
- **Coverage** — number of sources actually used in the response

### Step 12 — TTS Voice Output (Speak Button)
Every bot response now has a **Speak** button that:
1. Calls the `/tts` backend endpoint to validate and truncate the text (max 4000 chars)
2. Uses browser `SpeechSynthesis` to read the response aloud
3. Button becomes **Stop** while speaking — click again to stop
4. If `/tts` endpoint returns `tts_available: false` → shows toast: *"Voice output not available. Showing text only."*
5. If browser `SpeechSynthesis` is unavailable → shows toast: *"Voice output is not supported in this browser."*
6. If speech fails mid-playback → shows toast: *"Voice output failed. Showing text only."*

---

## Environment Variables
| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key |
| `SERPAPI_API_KEY` | Yes | — | SerpAPI key for web search |
| `CHROMA_PERSIST_DIR` | No | `./chroma_db` | ChromaDB storage path |
| `GEMINI_CHAT_MODEL` | No | `gemini-2.5-flash-lite` | Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | No | `gemini-embedding-001` | Gemini embedding model |

---

## What Was Added (vs Fixed Build) — Doc Gap Fixes

### Step 1 — Multilingual STT (Voice Input Language)
- `recognition.lang` is no longer hardcoded to `en-US`.
- After the first query, the backend detects the query language (via Gemini) and returns a `detected_lang` BCP-47 code (e.g. `hi-IN`, `fr-FR`, `ar-SA`).
- The frontend stores this in `detectedLang` and applies it to all subsequent `SpeechRecognition` sessions so the STT engine matches the user's language.

### Step 1 — Energy-Based Automatic Noise Gating
- Per doc: *"Audio filtering using automatic energy-based learning"*.
- When the mic opens, the frontend requests the raw `MediaStream` and attaches a Web Audio `AnalyserNode`.
- On each STT result, `getMicEnergy()` computes the RMS amplitude of the mic signal.
- If the energy is below a near-silence threshold (< 4 RMS units), the transcript is discarded with the toast: *"Low audio signal detected. Please speak closer to your microphone."*
- This prevents ambient noise bleed-through transcripts from reaching the pipeline.

### Step 1 — Noise Filtering via Ranking (RAG requirement)
- Per doc: *"Noise filtering using Ranking + RAG"*.
- New `rank_query_noise(query)` function in `chain.py` runs after `preprocess_query()`.
- Scores each query for information density: signal tokens ÷ total tokens, with bonuses for question words (+0.15) and numeric content (+0.10).
- Queries scoring below 0.25 (pure filler/noise) are rejected with a user-facing error before they waste API quota.
- Score is logged for debugging: `Noise rank score: 0.XX`.

### Step 1 / Step 12 — Multilingual TTS (Voice Output Language)
- `utter.lang` and the `/tts` API call `lang` field are no longer hardcoded to `en-US`.
- Both now use `detectedLang`, so when Owlix responds in Hindi, Arabic, French, etc., the browser's `SpeechSynthesis` engine uses the correct voice.

### Step 7 — `detected_lang` in LLM Response
- System prompt updated: LLM must return `"detected_lang"` as a BCP-47 code in every JSON response.
- `QueryResponse` Pydantic model now includes `detected_lang: Optional[str] = "en-US"`.
- This field is propagated end-to-end: LLM → backend → frontend → STT/TTS.
