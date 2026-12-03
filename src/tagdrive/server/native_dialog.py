"""Select a local directory using a desktop dialog in a separate process."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

_TK_DIALOG = """
import sys
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
try:
    path = filedialog.askdirectory(parent=root, title=sys.argv[1], initialdir=sys.argv[2], mustexist=True)
    sys.stdout.reconfigure(encoding="utf-8")
    print(path)
finally:
    root.destroy()
"""

_MAC_DIALOG = """
on run argv
    try
        return POSIX path of (choose folder with prompt (item 1 of argv) default location (POSIX file (item 2 of argv)))
    on error number -128
        return ""
    end try
end run
"""


class NativeDialogUnavailable(Exception):
    """The picker could not open or failed to return a usable result."""


def dialog_command(platform: str, available: Callable[[str], str | None], title: str,
                   start: Path) -> list[str] | None:
    start_path = str(start)
    if platform.startswith("linux"):
        if zenity := available("zenity"):
            initial = start_path if start_path.endswith(os.sep) else start_path + os.sep
            return [zenity, "--file-selection", "--directory", f"--title={title}", f"--filename={initial}"]
        if kdialog := available("kdialog"):
            return [kdialog, "--getexistingdirectory", start_path, "--title", title]
    if platform.startswith("linux") or platform == "win32":
        return [sys.executable, "-c", _TK_DIALOG, title, start_path]
    if platform == "darwin" and (osascript := available("osascript")):
        return [osascript, "-e", _MAC_DIALOG, title, start_path]
    return None


def run_native_dialog(title: str, start: Path) -> str | None:
    platform = sys.platform
    if platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise NativeDialogUnavailable
    command = dialog_command(platform, shutil.which, title, start)
    if command is None:
        raise NativeDialogUnavailable
    linux_native = platform.startswith("linux") and command[0] != sys.executable
    try:
        result = subprocess.run(command, capture_output=True, encoding="utf-8")
    except (OSError, UnicodeError, subprocess.SubprocessError) as error:
        raise NativeDialogUnavailable from error
    if linux_native and result.returncode == 1 and not (result.stdout or result.stderr.strip()):
        return None
    if result.returncode:
        raise NativeDialogUnavailable
    path = result.stdout.removesuffix("\n")
    if not path and linux_native:
        raise NativeDialogUnavailable
    return path or None
