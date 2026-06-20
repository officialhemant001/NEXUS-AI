"""
JARVIS AI Desktop Assistant
============================
Main entry point. Bootstraps all subsystems and runs the main event loop.

Startup sequence:
1. Logging setup
2. Settings validation
3. Database / memory initialisation
4. Agent and tool initialisation
5. AI brain wiring
6. TTS worker start
7. Wake word detector start
8. Main interaction loop

Run with:
    python main.py

Modes:
    Default: Full voice mode (wake word → listen → respond → speak)
    --text:  Text input mode (type instead of speaking, useful for testing)
    --debug: Verbose logging
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import signal
import sys
from pathlib import Path

# Force UTF-8 on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# ── Suppress HuggingFace noise before any HF import ───────────────────────────
import os as _os
import warnings as _warnings

_os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # no Dev Mode needed
_os.environ.setdefault("HF_HUB_VERBOSITY", "error")              # silence rate-limit nag
_warnings.filterwarnings("ignore", message=".*symlinks.*", category=UserWarning)
_warnings.filterwarnings("ignore", message=".*unauthenticated.*", category=UserWarning)
del _os, _warnings

# ── Rich console for beautiful output ──────────────────────────────────────────
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich import print as rprint

console = Console()


def setup_logging(debug: bool = False) -> None:
    """Configure rotating file + console logging."""
    import colorlog
    from logging.handlers import RotatingFileHandler

    from config.settings import settings

    log_level = logging.DEBUG if debug else getattr(logging, settings.log_level)
    log_file = settings.log_dir / "jarvis.log"

    # File handler
    file_handler = RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    # Console handler (colored)
    console_handler = colorlog.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(
        colorlog.ColoredFormatter(
            "%(log_color)s%(levelname)-8s%(reset)s | %(name)-25s | %(message)s"
        )
    )

    logging.basicConfig(
        level=logging.DEBUG,
        handlers=[file_handler, console_handler],
        force=True,
    )

    # Suppress noisy third-party loggers
    for noisy in ("httpx", "httpcore", "openai", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# JARVIS Application
# ──────────────────────────────────────────────────────────────────────────────

class JarvisApp:
    """
    Top-level application class.

    Owns and wires all subsystems. Manages the main async event loop
    and graceful shutdown on Ctrl+C or SIGTERM.
    """

    def __init__(self, text_mode: bool = False) -> None:
        self._text_mode = text_mode
        self._running = False
        self._loop: asyncio.AbstractEventLoop | None = None

        # Subsystems (initialised in start())
        self._brain = None
        self._tts = None
        self._stt = None
        self._wake_detector = None
        self._memory = None
        self._productivity_agent = None

    async def start(self) -> None:
        """Initialise all subsystems and start the assistant."""
        self._print_banner()

        # 1. Validate settings
        from config.settings import settings

        console.print("[bold cyan]► Initialising JARVIS AI...[/]")

        # 2. Memory system
        console.print("[cyan]  ► Initialising memory system...[/]")
        from memory.memory_manager import MemoryManager
        self._memory = MemoryManager()
        await self._memory.initialize()

        # 3. TTS
        console.print("[cyan]  ► Initialising voice output (TTS)...[/]")
        from voice.text_to_speech import TextToSpeech
        self._tts = TextToSpeech()
        await self._tts.start_worker()

        # 4. Security
        from security.permissions import PermissionManager
        permission_manager = PermissionManager(
            confirmation_callback=self._voice_confirmation
        )

        # 5. Agents
        console.print("[cyan]  ► Initialising agents...[/]")
        from agents.pc_agent import PCAgent
        from agents.browser_agent import BrowserAgent
        from agents.file_agent import FileAgent
        from agents.search_agent import SearchAgent
        from agents.productivity_agent import ProductivityAgent
        from memory.database import Database

        pc_agent = PCAgent()
        browser_agent = BrowserAgent()
        file_agent = FileAgent()
        search_agent = SearchAgent()

        self._productivity_agent = ProductivityAgent(
            db=self._memory._db,
            on_reminder=self._on_reminder,
        )
        loop = asyncio.get_running_loop()
        self._productivity_agent.start_reminder_scheduler(loop)

        # 6. DeepSeek client
        console.print("[cyan]  ► Connecting to DeepSeek API...[/]")
        from ai.deepseek_client import DeepSeekClient
        deepseek_client = DeepSeekClient()

        # 7. Tool router
        from ai.tool_router import ToolRouter
        tool_router = ToolRouter(
            pc_agent=pc_agent,
            browser_agent=browser_agent,
            file_agent=file_agent,
            search_agent=search_agent,
            productivity_agent=self._productivity_agent,
            memory_manager=self._memory,
            permission_manager=permission_manager,
        )

        # 8. Brain
        from ai.brain import JarvisBrain
        self._brain = JarvisBrain(
            deepseek_client=deepseek_client,
            tool_router=tool_router,
            memory_manager=self._memory,
            on_thinking=self._on_thinking,
            on_tool_call=self._on_tool_call,
        )

        # 9. STT (if voice mode)
        if not self._text_mode:
            console.print("[cyan]  ► Loading Whisper speech recognition...[/]")
            from voice.speech_to_text import SpeechToText
            self._stt = SpeechToText()

        console.print("\n[bold green]✓ JARVIS is ready.[/]\n")

        # 10. Startup greeting
        await self._tts.speak_now("Hello Boss, I am ready. How can I help you?")

        # 11. Main loop
        self._running = True
        if self._text_mode:
            await self._text_input_loop()
        else:
            await self._voice_input_loop()

    async def _voice_input_loop(self) -> None:
        """
        Full voice interaction loop.

        1. Wake word detection (background thread via WakeWordDetector)
        2. On detection: listen for command via STT
        3. Process with AI brain
        4. Speak response via TTS
        """
        from voice.wake_word import WakeWordDetector, _next_wake_response

        console.print(f"[bold]Say [yellow]'Jarvis'[/yellow] to activate, [red]Ctrl+C[/red] to quit.[/]")
        console.print()

        # Synchronisation event: wake word detected
        wake_event = asyncio.Event()

        def on_wake_detected():
            """Called from wake word background thread."""
            loop = asyncio.get_running_loop()
            loop.call_soon_threadsafe(wake_event.set)

        self._wake_detector = WakeWordDetector(on_detected=on_wake_detected)
        self._wake_detector.start()

        try:
            while self._running:
                # Wait for wake word
                await wake_event.wait()
                wake_event.clear()

                if not self._running:
                    break

                # Stop wake detector to avoid microphone stream conflict
                if self._wake_detector:
                    self._wake_detector.stop()
                    self._wake_detector = None

                # Respond to wake word
                wake_response = _next_wake_response()
                console.print(f"\n[bold yellow]JARVIS:[/] [italic]{wake_response}[/]")
                await self._tts.speak_now(wake_response)

                # Listen for command
                console.print("[dim]Listening...[/]")
                result = self._stt.listen_and_transcribe(timeout=8.0)

                if result and result.text.strip():
                    user_text = result.text.strip()
                    console.print(f"\n[bold blue]You:[/] {user_text}")

                    # Check for exit commands
                    if self._is_exit_command(user_text):
                        await self._shutdown("Voice command")
                        break

                    # Process with AI brain
                    await self._process_and_respond(user_text)
                else:
                    console.print("[dim]No speech detected.[/]")

                # Restart wake word detector for the next turn
                if self._running:
                    self._wake_detector = WakeWordDetector(on_detected=on_wake_detected)
                    self._wake_detector.start()

        except asyncio.CancelledError:
            pass
        finally:
            if self._wake_detector:
                self._wake_detector.stop()

    async def _text_input_loop(self) -> None:
        """Text input mode — type commands instead of speaking."""
        console.print("[bold]Text mode active. Type your command and press Enter.[/]")
        console.print("[dim]Type 'quit' or 'exit' to stop.[/]\n")

        while self._running:
            try:
                loop = asyncio.get_running_loop()
                user_text = await loop.run_in_executor(
                    None, lambda: input("You: ").strip()
                )
            except (EOFError, KeyboardInterrupt):
                break

            if not user_text:
                continue

            if self._is_exit_command(user_text):
                await self._shutdown("Text command")
                break

            await self._process_and_respond(user_text)

    async def _process_and_respond(self, user_text: str) -> None:
        """Process user input through the brain and speak the response."""
        try:
            response = await self._brain.process(user_text)
            console.print(f"\n[bold yellow]JARVIS:[/] {response}\n")
            await self._tts.speak(response)
        except Exception as e:
            error_msg = f"I encountered an error: {str(e)}"
            logger.error("Process error: %s", e, exc_info=True)
            console.print(f"\n[bold red]Error:[/] {error_msg}")
            await self._tts.speak(error_msg)

    async def _on_reminder(self, reminder_text: str) -> None:
        """Called when a reminder fires."""
        console.print(f"\n[bold magenta]⏰ REMINDER:[/] {reminder_text}")
        await self._tts.speak_now(reminder_text)

    async def _voice_confirmation(self, description: str) -> bool:
        """
        Ask for user confirmation via voice/text.
        Returns True if confirmed.
        """
        prompt = f"Confirm this action: {description}. Please say yes or no."
        console.print(f"\n[bold red]⚠ Confirmation:[/] {description}")
        await self._tts.speak_now(prompt)

        if self._text_mode or not self._stt:
            # Text confirmation
            loop = asyncio.get_running_loop()
            answer = await loop.run_in_executor(None, lambda: input("Confirm? (yes/no): "))
            return answer.strip().lower() in ("yes", "y")
        else:
            # Voice confirmation
            result = self._stt.listen_and_transcribe(timeout=5.0)
            if result and result.text:
                return any(word in result.text.lower() for word in ("yes", "yeah", "confirm", "ok", "sure"))
            return False

    @staticmethod
    def _on_thinking() -> None:
        """Called when JARVIS starts processing."""
        console.print("[dim italic]Thinking...[/]")

    @staticmethod
    def _on_tool_call(func_name: str, args: dict) -> None:
        """Called when a tool is about to be executed."""
        console.print(f"[dim]  ⚙ Executing: {func_name}({', '.join(f'{k}={v}' for k, v in args.items())})[/]")

    async def _shutdown(self, reason: str = "User request") -> None:
        """Graceful shutdown."""
        console.print(f"\n[bold]Shutting down JARVIS ({reason})...[/]")
        self._running = False

        farewell = "Goodbye. JARVIS signing off."
        console.print(f"[bold yellow]JARVIS:[/] {farewell}")

        try:
            await self._tts.speak_now(farewell)
            await asyncio.sleep(0.5)
            await self._tts.stop_worker()
        except Exception:
            pass

        if self._productivity_agent:
            self._productivity_agent.stop_reminder_scheduler()

        if self._memory:
            await self._memory.close()

        console.print("[green]Shutdown complete.[/]")

    @staticmethod
    def _is_exit_command(text: str) -> bool:
        """Check if user wants to exit."""
        exit_phrases = {"quit", "exit", "goodbye", "bye", "shutdown", "stop", "farewell"}
        lower = text.lower().strip().rstrip(".")
        return lower in exit_phrases or lower.startswith(("quit", "exit", "bye", "goodbye"))

    @staticmethod
    def _print_banner() -> None:
        """Print the JARVIS startup banner."""
        banner = Text()
        banner.append("  ===========================================\n", style="dim cyan")
        banner.append("         J.A.R.V.I.S  AI  ASSISTANT\n", style="bold cyan")
        banner.append("   Just A Rather Very Intelligent System\n", style="italic cyan")
        banner.append("  ===========================================\n", style="dim cyan")
        banner.append("   Brain: DeepSeek LLM  |  Ears: Whisper\n", style="dim white")
        banner.append("   Mouth: Neural TTS    |  Hands: PyAutoGUI\n", style="dim white")
        banner.append("   Memory: SQLite + ChromaDB\n", style="dim white")
        console.print(Panel(banner, border_style="cyan"))
        console.print()


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="JARVIS AI Desktop Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                  # Full voice mode
  python main.py --text           # Text input mode (no microphone needed)
  python main.py --text --debug   # Text mode with verbose logging
        """,
    )
    parser.add_argument(
        "--text", action="store_true", help="Use text input instead of voice"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable verbose debug logging"
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    setup_logging(debug=args.debug)
    logger.info("JARVIS starting. text_mode=%s, debug=%s", args.text, args.debug)

    app = JarvisApp(text_mode=args.text)

    # Handle Ctrl+C
    # Note: Signal handlers are registered after the loop starts, inside the running loop.
    # We store a reference to retrieve it after asyncio.run() begins.
    _loop_ref: list = []
    _loop_ref: list = [asyncio.get_running_loop()]

    def signal_handler():
        if _loop_ref:
            _loop_ref[0].create_task(app._shutdown("SIGINT"))

    # Handle Ctrl+C — register signal handlers using the running loop
    if sys.platform != "win32":
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGINT, signal_handler)
        loop.add_signal_handler(signal.SIGTERM, signal_handler)

    try:
        await app.start()
    except KeyboardInterrupt:
        await app._shutdown("KeyboardInterrupt")
    except Exception as e:
        logger.critical("Fatal error: %s", e, exc_info=True)
        console.print(f"\n[bold red]Fatal error:[/] {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
