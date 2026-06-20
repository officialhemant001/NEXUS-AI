# JARVIS AI — Local Windows Desktop Assistant

JARVIS (Just A Rather Very Intelligent System) is a powerful, locally-run Windows desktop AI assistant powered by DeepSeek LLM. It supports voice-first operation (wake word detection, local speech-to-text, and high-quality neural text-to-speech) as well as text-only modes. 

JARVIS is equipped with powerful system control agents, web search capability, local vector/semantic memory, and standard database persistence.

---

## 🚀 Key Features

*   **Voice Control & Interaction**:
    *   **Wake Word Detection**: Listen for "Jarvis" using Porcupine.
    *   **Speech-to-Text (STT)**: Local, high-precision audio transcription using `faster-whisper`.
    *   **Text-to-Speech (TTS)**: High-quality, natural neural voices using `edge-tts`, with offline fallback (`pyttsx3`).
*   **System Automation & Control (`PCAgent`)**:
    *   Open and close desktop applications by name.
    *   Get resource utilization (CPU, RAM, Disk, battery status).
    *   Simulate key presses, hotkeys, and mouse operations.
    *   Capture screenshots.
    *   Execute safe shell commands.
*   **Web Browser Operations (`BrowserAgent` / `SearchAgent`)**:
    *   Perform search queries in the browser or search directly and retrieve summaries from DuckDuckGo.
    *   Open specific URLs.
*   **Vector & Database Memory System (`MemoryManager`)**:
    *   **SQLite DB**: Full conversation logs, user preferences, notes, and tasks.
    *   **Vector DB**: Semantic recall utilizing a local ChromaDB instance and SentenceTransformers.
*   **Productivity Tools**:
    *   Create and retrieve notes.
    *   Add, complete, and track tasks.
    *   Set scheduled reminders that notify you dynamically in the background.
*   **Security Gating**:
    *   Audit and permission gates for destructive file operations and system command execution.

---

## 🛠️ Project Structure

```text
jarvis-ai/
│
├── agents/             # System agents (PC, Browser, File, Productivity, Search)
├── ai/                 # LLM brain, prompts, and tool routing
├── config/             # Environment, models, settings, and constants
├── data/               # Persistent database (SQLite, ChromaDB)
├── logs/               # Output logs
├── memory/             # Database/semantic memory logic
├── screenshots/        # Saved screenshots
├── security/           # Permission manager and safety controls
├── tests/              # Pytest test suite
├── voice/              # STT, TTS, and wake word modules
│
├── .env.example        # Configuration template
├── main.py             # Application entry point
├── pytest.ini          # Pytest configurations
├── requirements.txt    # Package dependencies
└── pyproject.toml      # Build metadata and installation config
```

---

## 📋 Prerequisites

*   Python 3.10 or higher.
*   Windows OS (for full PCAgent capabilities).

---

## ⚙️ Installation & Setup

1.  **Clone the Repository**:
    ```bash
    git clone <repository-url>
    cd jarvis-ai
    ```

2.  **Set Up a Virtual Environment**:
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -e .
    ```

4.  **Configure Environment Variables**:
    *   Copy `.env.example` to `.env`.
    *   Edit `.env` and fill in your DeepSeek API key:
        ```env
        DEEPSEEK_API_KEY=your-api-key-here
        ```

5.  **Initialize Playwright** (optional, for advanced web automation):
    ```bash
    playwright install
    ```

---

## 🏃 Usage

Launch JARVIS in text mode (no microphone required):
```bash
python main.py --text
```

Launch JARVIS in full voice mode (requires working microphone):
```bash
python main.py
```

---

## 🧪 Testing

To run the full suite of automated unit tests:
```bash
python -m pytest tests/ -v
```
