"""Vercel entrypoint: serves the same Gradio app as the Space, mounted on FastAPI.

Vercel runs the app as a function whose only writable folder is /tmp, and it has no system fonts,
so the settings below must be in place before app.py is imported.
"""
import os
import time
from pathlib import Path

STARTED = time.perf_counter()

os.environ.setdefault("HF_HOME", "/tmp/huggingface")
os.environ.setdefault("GRADIO_TEMP_DIR", "/tmp/gradio")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("REPORT_FONT_DIR", str(Path(__file__).parent / "fonts" / "dejavu"))
# scripts/deploy_vercel.sh copies the dataset files in, so a cold start reads them from disk instead of making five
# slow downloads from the Hub.
BUNDLED_DATA = Path(__file__).parent / "vercel_data"
if (BUNDLED_DATA / "businesses.parquet").exists():
    os.environ.setdefault("LOCAL_DATA_DIR", str(BUNDLED_DATA))

import gradio as gr  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from app import CSS, FONTS, THEME, demo  # noqa: E402

# Gradio's front-end files under /assets/ have a hash of their content in the name, so the browser and Vercel's CDN may
# keep them for good. Otherwise each of the ~20 files the page loads makes a round trip to the function.
IMMUTABLE = [(b"cache-control", b"public, max-age=31536000, immutable"),
             (b"vercel-cdn-cache-control", b"public, max-age=31536000")]


class CacheAssets:
    """Plain ASGI middleware: Starlette's BaseHTTPMiddleware can break Gradio's streamed responses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/assets/"):
            return await self.app(scope, receive, send)

        async def send_cached(message):
            if message["type"] == "http.response.start" and message["status"] == 200:
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"cache-control"]
                message = {**message, "headers": headers + IMMUTABLE}
            await send(message)

        await self.app(scope, receive, send_cached)


app = gr.mount_gradio_app(FastAPI(), demo, path="/", css=CSS, theme=THEME, head=FONTS, ssr_mode=False)
app.add_middleware(CacheAssets)
print(f"Cold start: app ready in {time.perf_counter() - STARTED:.1f}s (data from {os.environ.get('LOCAL_DATA_DIR') or 'the Hub'})", flush=True)
