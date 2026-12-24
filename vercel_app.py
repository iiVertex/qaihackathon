"""Vercel entrypoint: serves the same Gradio app as the Space, mounted on FastAPI.

Vercel runs the app as a function whose only writable folder is /tmp, and it has no system fonts,
so the settings below must be in place before app.py is imported.
"""
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/huggingface")
os.environ.setdefault("GRADIO_TEMP_DIR", "/tmp/gradio")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("REPORT_FONT_DIR", str(Path(__file__).parent / "fonts" / "dejavu"))

import gradio as gr  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from app import CSS, FONTS, THEME, demo  # noqa: E402

app = gr.mount_gradio_app(FastAPI(), demo, path="/", css=CSS, theme=THEME, head=FONTS, ssr_mode=False)
