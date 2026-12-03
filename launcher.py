"""Desktop application launcher for Ladder Telemetry & Replay Studio (.exe / .dmg)."""

from __future__ import annotations

import multiprocessing
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

from version import APP_NAME, APP_VERSION


def _setup_windowed_stdio() -> None:
    """Redirect stdout/stderr to a log file when running as a --windowed GUI bundle."""
    if sys.stdout is None or sys.stderr is None:
        log_path = Path(tempfile.gettempdir()) / "ladder_replay_studio.log"
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_fh
        if sys.stderr is None:
            sys.stderr = log_fh


def find_free_port(preferred: int = 8001, max_tries: int = 20) -> int:
    """Return `preferred` port if available, otherwise scan the next `max_tries` ports."""
    for offset in range(max_tries):
        port = preferred + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def _wait_for_server(port: int, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.15)
    return False


def _run_tk_controller(url: str, server: uvicorn.Server, thread: threading.Thread) -> bool:
    """Open a clean dark control window; return False if no GUI display is available."""
    try:
        import tkinter as tk
    except Exception:
        return False

    try:
        root = tk.Tk()
    except Exception:
        return False

    root.title(f"{APP_NAME} v{APP_VERSION}")
    root.geometry("460x215")
    root.resizable(False, False)
    root.configure(bg="#0b111b")

    tk.Label(
        root,
        text=f"{APP_NAME}",
        bg="#0b111b",
        fg="#e2e8f0",
        font=("Helvetica", 14, "bold"),
    ).pack(pady=(18, 2))

    tk.Label(
        root,
        text=f"Verzió: v{APP_VERSION}  •  Helyi szerver fut",
        bg="#0b111b",
        fg="#10b981",
        font=("Helvetica", 10, "bold"),
    ).pack(pady=(0, 8))

    tk.Label(
        root,
        text=url,
        bg="#121b29",
        fg="#38bdf8",
        font=("Courier", 12, "bold"),
        padx=14,
        pady=6,
    ).pack(pady=(0, 14))

    btn_row = tk.Frame(root, bg="#0b111b")
    btn_row.pack()

    tk.Button(
        btn_row,
        text="Megnyitás böngészőben",
        command=lambda: webbrowser.open(url),
        bg="#0284c7",
        fg="#ffffff",
        activebackground="#0ea5e9",
        relief="flat",
        padx=14,
        pady=7,
        font=("Helvetica", 10, "bold"),
        cursor="hand2",
    ).pack(side="left", padx=6)

    def shutdown_app() -> None:
        server.should_exit = True
        root.after(150, root.destroy)

    tk.Button(
        btn_row,
        text="Szerver leállítása / Kilépés",
        command=shutdown_app,
        bg="#334155",
        fg="#f8fafc",
        activebackground="#f43f5e",
        relief="flat",
        padx=14,
        pady=7,
        font=("Helvetica", 10, "bold"),
        cursor="hand2",
    ).pack(side="left", padx=6)

    root.protocol("WM_DELETE_WINDOW", shutdown_app)

    def poll_thread() -> None:
        if not thread.is_alive():
            try:
                root.destroy()
            except Exception:
                pass
            return
        root.after(400, poll_thread)

    root.after(400, poll_thread)
    root.mainloop()
    return True


def main(open_browser: bool = True) -> None:
    multiprocessing.freeze_support()
    _setup_windowed_stdio()

    from app import app as fastapi_app

    port = find_free_port(8001)
    url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    if _wait_for_server(port) and open_browser:
        webbrowser.open(url)

    gui_started = _run_tk_controller(url, server, server_thread)
    if not gui_started:
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True

    server.should_exit = True
    server_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
