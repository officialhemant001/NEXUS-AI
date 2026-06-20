"""
JARVIS AI — File Management Agent
====================================
Safe file and folder operations.

Capabilities:
- Create, read, copy, move, delete files
- Create and list folders
- Smart path resolution (relative → absolute)
- Blocked system path protection (enforced by PermissionManager)
- File content summarisation for large files
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiofiles

logger = logging.getLogger(__name__)

# Default workspace root — operations are sandboxed here unless absolute path given
DEFAULT_WORKSPACE = Path.home() / "Documents" / "JARVIS"
MAX_READ_SIZE_BYTES = 100_000  # 100KB max before truncating read output


class FileAgent:
    """
    Agent for file system operations.

    Automatically creates the JARVIS workspace folder if it doesn't exist.
    Relative paths are resolved relative to the workspace.
    """

    def __init__(self, workspace: Optional[Path] = None) -> None:
        self._workspace = workspace or DEFAULT_WORKSPACE
        self._workspace.mkdir(parents=True, exist_ok=True)
        logger.info("FileAgent workspace: %s", self._workspace)

    def _resolve_path(self, path: str) -> Path:
        """
        Resolve a path string to an absolute Path.

        - Absolute paths (e.g., C:\\Users\\...) are used as-is.
        - Relative paths are resolved relative to the JARVIS workspace.
        - Expands ~ and environment variables.
        """
        expanded = os.path.expandvars(os.path.expanduser(path))
        p = Path(expanded)
        if not p.is_absolute():
            p = self._workspace / p
        return p.resolve()

    async def create_file(self, path: str, content: str = "") -> str:
        """
        Create a file with optional content.

        Args:
            path: File path (relative to workspace or absolute).
            content: Text content to write.

        Returns:
            Confirmation message.
        """
        target = self._resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        try:
            async with aiofiles.open(target, mode="w", encoding="utf-8") as f:
                await f.write(content)
            size = target.stat().st_size
            logger.info("Created file: %s (%d bytes)", target, size)
            return f"File created: {target} ({size} bytes)"
        except Exception as e:
            logger.error("Failed to create file %s: %s", target, e)
            return f"Failed to create file: {str(e)}"

    async def read_file(self, path: str) -> str:
        """
        Read and return file content.

        Truncates output if file is larger than MAX_READ_SIZE_BYTES.
        """
        target = self._resolve_path(path)

        if not target.exists():
            return f"File not found: {target}"
        if not target.is_file():
            return f"Path is not a file: {target}"

        try:
            file_size = target.stat().st_size
            async with aiofiles.open(target, mode="r", encoding="utf-8", errors="replace") as f:
                content = await f.read(MAX_READ_SIZE_BYTES)

            truncated = file_size > MAX_READ_SIZE_BYTES
            header = f"File: {target} ({file_size} bytes)\n{'─'*60}\n"
            footer = f"\n{'─'*60}\n... [truncated — {file_size - MAX_READ_SIZE_BYTES} bytes remaining]" if truncated else ""
            return header + content + footer
        except Exception as e:
            logger.error("Failed to read file %s: %s", target, e)
            return f"Failed to read file: {str(e)}"

    async def list_directory(self, path: str = ".") -> str:
        """
        List directory contents with sizes and modification times.
        """
        target = self._resolve_path(path)

        if not target.exists():
            return f"Directory not found: {target}"
        if not target.is_dir():
            return f"Path is not a directory: {target}"

        try:
            entries = []
            for item in sorted(target.iterdir()):
                try:
                    stat = item.stat()
                    mod_time = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    if item.is_dir():
                        size_str = "<DIR>"
                    else:
                        size = stat.st_size
                        size_str = (
                            f"{size} B" if size < 1024
                            else f"{size / 1024:.1f} KB" if size < 1024 ** 2
                            else f"{size / 1024 ** 2:.1f} MB"
                        )
                    entries.append(f"  {'📁' if item.is_dir() else '📄'} {item.name:<40} {size_str:<12} {mod_time}")
                except PermissionError:
                    entries.append(f"  🔒 {item.name} (permission denied)")

            header = f"Directory listing: {target}\n{'─' * 70}\n"
            content = "\n".join(entries) if entries else "  (empty directory)"
            footer = f"\n{'─' * 70}\n{len(entries)} item(s)"
            return header + content + footer

        except Exception as e:
            logger.error("Failed to list directory %s: %s", target, e)
            return f"Failed to list directory: {str(e)}"

    async def create_folder(self, path: str) -> str:
        """Create a folder (and all intermediate directories)."""
        target = self._resolve_path(path)
        try:
            target.mkdir(parents=True, exist_ok=True)
            logger.info("Created folder: %s", target)
            return f"Folder created: {target}"
        except Exception as e:
            logger.error("Failed to create folder %s: %s", target, e)
            return f"Failed to create folder: {str(e)}"

    async def delete_file(self, path: str) -> str:
        """
        Delete a file.

        ⚠️ Should only be called after PermissionManager confirmation.
        """
        target = self._resolve_path(path)
        if not target.exists():
            return f"File not found: {target}"

        try:
            if target.is_file():
                target.unlink()
                logger.warning("Deleted file: %s", target)
                return f"File deleted: {target}"
            elif target.is_dir():
                return f"'{target}' is a directory. Use delete_folder to remove directories."
            else:
                return f"Cannot delete: {target}"
        except Exception as e:
            logger.error("Failed to delete %s: %s", target, e)
            return f"Failed to delete file: {str(e)}"

    async def copy_file(self, source: str, destination: str) -> str:
        """Copy a file from source to destination."""
        src = self._resolve_path(source)
        dst = self._resolve_path(destination)

        if not src.exists():
            return f"Source not found: {src}"

        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: shutil.copy2(str(src), str(dst)))
            logger.info("Copied: %s → %s", src, dst)
            return f"Copied: {src} → {dst}"
        except Exception as e:
            return f"Copy failed: {str(e)}"

    async def move_file(self, source: str, destination: str) -> str:
        """Move a file from source to destination."""
        src = self._resolve_path(source)
        dst = self._resolve_path(destination)

        if not src.exists():
            return f"Source not found: {src}"

        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: shutil.move(str(src), str(dst)))
            logger.info("Moved: %s → %s", src, dst)
            return f"Moved: {src} → {dst}"
        except Exception as e:
            return f"Move failed: {str(e)}"

    @property
    def workspace(self) -> Path:
        return self._workspace
