"""
JARVIS AI — PC Control Agent
==============================
Real Windows PC automation using PyAutoGUI, psutil, and subprocess.

Capabilities:
- Open/close applications by name or path
- Get system resource info (CPU, RAM, disk, battery)
- Keyboard and mouse control
- Screenshot capture
- Window management
- Safe shell command execution
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
import pyautogui

from config.settings import settings

logger = logging.getLogger(__name__)

# PyAutoGUI safety settings
pyautogui.PAUSE = settings.pyautogui_pause
pyautogui.FAILSAFE = True  # Move mouse to corner to abort

# Common application name → executable/path mappings for Windows
APP_MAP: dict[str, str] = {
    # Browsers
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "firefox": "firefox.exe",
    "mozilla firefox": "firefox.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    # Development
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "notepad": "notepad.exe",
    "notepad++": "notepad++.exe",
    "pycharm": "pycharm64.exe",
    # System
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
    "task manager": "taskmgr.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    # Communication
    "spotify": "Spotify.exe",
    "discord": "Discord.exe",
    "teams": "ms-teams.exe",
    "microsoft teams": "Teams.exe",
    "zoom": "Zoom.exe",
    "slack": "slack.exe",
    # Office
    "word": "WINWORD.EXE",
    "excel": "EXCEL.EXE",
    "powerpoint": "POWERPNT.EXE",
    "outlook": "OUTLOOK.EXE",
}


class PCAgent:
    """
    Windows PC automation agent.

    All methods are async-safe; heavy operations run in thread executors.
    """

    def __init__(self) -> None:
        settings.screenshot_dir.mkdir(parents=True, exist_ok=True)
        logger.info("PCAgent initialised.")

    async def open_application(self, app_name: str) -> str:
        """
        Open an application by name.

        Args:
            app_name: Application name (e.g., "Chrome", "VS Code").

        Returns:
            Success/failure message.
        """
        if not app_name:
            return "No application name provided."

        normalized = app_name.lower().strip()
        executable = APP_MAP.get(normalized, app_name)

        logger.info("Opening application: %s → %s", app_name, executable)

        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._launch_app, executable)
            await asyncio.sleep(1.5)  # Give app time to start
            return f"Opened {app_name} successfully."
        except Exception as e:
            logger.error("Failed to open %s: %s", app_name, e)
            return f"Could not open {app_name}: {str(e)}"

    def _launch_app(self, executable: str) -> None:
        """Launch an application (synchronous, runs in executor)."""
        # Try subprocess first for cleaner launching
        try:
            subprocess.Popen(
                executable,
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        except Exception:
            # Fallback to os.startfile on Windows
            if sys.platform == "win32":
                os.startfile(executable)
            else:
                raise

    async def close_application(self, app_name: str) -> str:
        """
        Close an application by name (kills its processes).

        Args:
            app_name: Application name to close.

        Returns:
            Success/failure message.
        """
        normalized = app_name.lower().strip()
        executable = APP_MAP.get(normalized, app_name)
        # Remove .exe extension for process name matching
        proc_name = Path(executable).stem.lower()

        killed_count = 0
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                if proc.info["name"].lower().startswith(proc_name):
                    proc.terminate()
                    killed_count += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        if killed_count > 0:
            logger.info("Closed %d process(es) for: %s", killed_count, app_name)
            return f"Closed {app_name} ({killed_count} process{'es' if killed_count > 1 else ''})."
        else:
            return f"No running process found for '{app_name}'."

    async def get_system_info(self) -> str:
        """Return formatted system resource information."""
        loop = asyncio.get_running_loop()
        info = await loop.run_in_executor(None, self._collect_system_info)
        return info

    def _collect_system_info(self) -> str:
        """Collect system stats synchronously (runs in executor)."""
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_count = psutil.cpu_count()
        cpu_freq = psutil.cpu_freq()

        ram = psutil.virtual_memory()
        ram_used_gb = ram.used / (1024 ** 3)
        ram_total_gb = ram.total / (1024 ** 3)

        if sys.platform == "win32":
            disk = psutil.disk_usage("C:\\")
        else:
            disk = psutil.disk_usage("/")
        disk_used_gb = disk.used / (1024 ** 3)
        disk_total_gb = disk.total / (1024 ** 3)

        battery = psutil.sensors_battery()
        battery_str = "N/A"
        if battery:
            status = "charging" if battery.power_plugged else "discharging"
            battery_str = f"{battery.percent:.0f}% ({status})"

        net = psutil.net_io_counters()

        return (
            f"System Status:\n"
            f"  CPU: {cpu_percent}% ({cpu_count} cores"
            + (f", {cpu_freq.current:.0f} MHz" if cpu_freq else "")
            + f")\n"
            f"  RAM: {ram_used_gb:.1f}GB / {ram_total_gb:.1f}GB ({ram.percent}% used)\n"
            f"  Disk: {disk_used_gb:.1f}GB / {disk_total_gb:.1f}GB ({disk.percent}% used)\n"
            f"  Battery: {battery_str}\n"
            f"  Network: ↑{net.bytes_sent / 1024**2:.1f}MB sent, ↓{net.bytes_recv / 1024**2:.1f}MB received"
        )

    async def list_running_apps(self) -> str:
        """List all running user-visible processes."""
        processes = []
        for proc in psutil.process_iter(["name", "pid", "memory_percent"]):
            try:
                info = proc.info
                if info["memory_percent"] and info["memory_percent"] > 0.1:
                    processes.append(
                        f"  {info['name']} (PID: {info['pid']}, "
                        f"RAM: {info['memory_percent']:.1f}%)"
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        processes.sort()
        return "Running applications:\n" + "\n".join(processes[:30])  # Top 30

    async def take_screenshot(self) -> str:
        """Capture a screenshot and save to the screenshots directory."""
        try:
            loop = asyncio.get_running_loop()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = settings.screenshot_dir / f"screenshot_{timestamp}.png"

            await loop.run_in_executor(
                None, lambda: pyautogui.screenshot(str(filename))
            )
            logger.info("Screenshot saved: %s", filename)
            return f"Screenshot saved to: {filename}"
        except Exception as e:
            logger.error("Screenshot failed: %s", e)
            return f"Screenshot failed: {str(e)}"

    async def press_key(self, key: str) -> str:
        """Press a keyboard key or key combination."""
        try:
            keys = [k.strip() for k in key.split("+")]
            loop = asyncio.get_running_loop()
            if len(keys) > 1:
                await loop.run_in_executor(None, lambda: pyautogui.hotkey(*keys))
                return f"Pressed hotkey: {key}"
            else:
                await loop.run_in_executor(None, lambda: pyautogui.press(keys[0]))
                return f"Pressed key: {key}"
        except Exception as e:
            return f"Key press failed: {str(e)}"

    async def type_text(self, text: str) -> str:
        """Type text using the keyboard."""
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None, lambda: pyautogui.typewrite(text, interval=0.05)
            )
            return f"Typed: {text[:50]}..."
        except Exception as e:
            return f"Type text failed: {str(e)}"

    async def move_mouse(self, x: int, y: int) -> str:
        """Move mouse to screen coordinates."""
        try:
            screen_w, screen_h = pyautogui.size()
            if not (0 <= x <= screen_w and 0 <= y <= screen_h):
                return f"Coordinates ({x}, {y}) out of screen bounds ({screen_w}x{screen_h})."
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None, lambda: pyautogui.moveTo(x, y, duration=0.3)
            )
            return f"Mouse moved to ({x}, {y})."
        except Exception as e:
            return f"Mouse move failed: {str(e)}"

    async def click(self, x: int | None = None, y: int | None = None) -> str:
        """Click at coordinates or at current mouse position."""
        try:
            loop = asyncio.get_running_loop()
            if x is not None and y is not None:
                await loop.run_in_executor(
                    None, lambda: pyautogui.click(x, y)
                )
                return f"Clicked at ({x}, {y})."
            else:
                await loop.run_in_executor(None, pyautogui.click)
                return "Clicked at current mouse position."
        except Exception as e:
            return f"Click failed: {str(e)}"

    async def run_shell_command(self, command: str, timeout: int = 30) -> str:
        """
        Run a shell command and return its output.

        Safety checks are handled by PermissionManager before calling this.
        """
        logger.info("Executing shell command: %s", command)
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                ),
            )

            output = result.stdout.strip() or result.stderr.strip() or "(no output)"
            logger.info("Shell command completed. Return code: %d", result.returncode)

            if len(output) > 1000:
                output = output[:1000] + "\n... (truncated)"

            return (
                f"Command: {command}\n"
                f"Exit code: {result.returncode}\n"
                f"Output:\n{output}"
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout} seconds: {command}"
        except Exception as e:
            return f"Shell command failed: {str(e)}"

    @staticmethod
    async def get_screen_size() -> str:
        """Return screen resolution."""
        w, h = pyautogui.size()
        return f"Screen resolution: {w}x{h}"
