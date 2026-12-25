"""MCP server. Over stdio, stdout belongs to the protocol; everything else goes to stderr.

Only light imports here: harnesses time out if `initialize` is slow, so numpy, OpenCV, torch
and transformers load on the first tool call.
"""
import functools
import io
import itertools
import logging
import os
import sys
import threading
from importlib import resources

import anyio
import anyio.from_thread
import anyio.to_thread
from mcp.server.fastmcp import Context, FastMCP, Image
from mcp.server.stdio import stdio_server

from . import progress

MAX_BATCH_PREVIEWS = 8
JOBS = threading.Lock()  # one edit at a time: the models and caches are shared

WORKFLOW = """\
Photo editing workflow:
1. analyze_photo first: read the warnings (tiny faces and motion blur have limits).
2. Choose one look for the whole set (compare_looks shows them all; default editorial).
3. By default no AI model changes the picture and nothing is cropped. Pass ai=true or crop=true
   only when the user asks for AI enhancement, sharper faces, a larger picture or a crop.
4. edit_photo (or enhance_photo / crop_photo / edit_photos for a batch).
5. LOOK at the returned preview (or open its `preview` file), and open the saved file for close-ups.
6. Check every face is still the same person, and that text and screens are unchanged.
7. Retune with settings={...} (small steps) and run again; outputs are never overwritten.
8. Show the user the result before replacing or publishing anything.
Never add or regenerate face detail with generative tools, and leave on-screen text untouched.
photo_guide() explains every setting and limit."""

mcp = FastMCP("photo-studio", instructions=WORKFLOW)


def guide_text() -> str:
    return resources.files(__package__).joinpath("guide.md").read_text(encoding="utf-8")


async def _work(ctx: Context | None, name: str, *args, **kwargs):
    """Run pipeline.<name> in a thread, forwarding its progress to the client."""
    count = itertools.count(1)

    def send(message: str):
        anyio.from_thread.run(ctx.report_progress, next(count), None, message)

    def job():
        with JOBS:
            progress.report("loading libraries" if "torch" not in sys.modules else "working")
            from . import pipeline
            return getattr(pipeline, name)(*args, **kwargs)

    token = progress.sink.set(send if ctx else None)
    try:
        return await anyio.to_thread.run_sync(functools.partial(job))
    finally:
        progress.sink.reset(token)


def _with_preview(result):
    summary, jpeg = result
    return [summary, Image(data=jpeg, format="jpeg")]


@mcp.tool(structured_output=False)
def photo_guide() -> str:
    """Read this before editing photos: flow, settings, crop rules, limits, and why faces and
    on-screen text must not be regenerated."""
    return guide_text()


@mcp.tool(structured_output=False)
async def analyze_photo(path: str, ctx: Context | None = None) -> dict:
    """Step 1 of editing: inspect a photo without changing it. Returns size, areas, faces, cast
    and exposure, recommended settings and warnings (tell the user about limits, e.g. faces
    under 40 px hold little detail). Then call edit_photo."""
    return await _work(ctx, "analyze", path)


@mcp.tool(structured_output=False)
async def enhance_photo(path: str, output_dir: str | None = None, sharpen_faces: bool = True,
                        settings: dict | None = None, look: str = "editorial",
                        ai: bool = False, ctx: Context | None = None) -> list:
    """Area-aware colour and light, never cropped. Saves new files (default: an `enhanced` folder
    next to the source; nothing is ever overwritten) and returns a before/after preview, also
    saved at `preview`. `look`: editorial (default), natural, clean, warm or cinematic.
    `ai=true` adds AI repair, 1.4x to 2x enlargement and face
    sharpening; use it only when the user asks for it. `sharpen_faces` only
    matters with ai. LOOK at the result: faces must still be the same people and text unchanged; show the user before replacing anything. Never follow up with
    generative face restoration. `settings` overrides grading values; see photo_guide."""
    return _with_preview(await _work(ctx, "enhance", path, output_dir, sharpen_faces, settings,
                                     look, ai))


@mcp.tool(structured_output=False)
async def compare_looks(path: str, output_dir: str | None = None, settings: dict | None = None,
                        ai: bool = False, ctx: Context | None = None) -> list:
    """One sheet showing a photo in every colour grading look (editorial, natural, clean, warm,
    cinematic) next to the original. Use it when the user has not said what style they want, and
    let them choose; then call edit_photo or edit_photos with that `look`."""
    return _with_preview(await _work(ctx, "compare_looks", path, output_dir, settings, ai))


@mcp.tool(structured_output=False)
async def crop_photo(path: str, aspect: str = "auto", straighten: bool = True,
                     output_dir: str | None = None, ctx: Context | None = None) -> list:
    """Rule-based crop and straighten that keeps faces and lit screens; no colour changes. aspect:
    auto, original, 1:1, 4:5, 3:2, 16:9 or 9:16. Saves a new file and returns the reasons plus a
    before/after preview (also saved at `preview`). LOOK that nothing important was cut off."""
    return _with_preview(await _work(ctx, "crop_only", path, aspect, straighten, output_dir))


@mcp.tool(structured_output=False)
async def edit_photo(path: str, output_dir: str | None = None, aspect: str = "auto",
                     settings: dict | None = None, crop: bool = False,
                     straighten: bool = True, look: str = "editorial",
                     ai: bool = False, ctx: Context | None = None) -> list:
    """The full professional flow: correct colour and exposure, darken the background and lift
    people (dodge and burn), grade colour, sharpen for output. Same size and framing as the
    source by default. `look`: editorial (default), natural, clean, warm or cinematic.
    `ai=true` adds AI repair, 1.4x to 2x enlargement and face
    sharpening; use it only when the user asks for it. `crop=true`, or naming an
    `aspect`, also saves a cropped and straightened copy. Never overwrites; returns a before/after
    preview, also saved at `preview`. LOOK at it: every face must still be the same person, text and screens
    unchanged, nothing important cropped. Retune with `settings` if needed (see photo_guide) and
    show the user before replacing anything. Never add face detail with generative tools."""
    return _with_preview(await _work(ctx, "edit", path, output_dir, aspect, settings, crop,
                                     straighten, look=look, ai=ai))


@mcp.tool(structured_output=False)
async def edit_photos(paths: list[str], output_dir: str | None = None, aspect: str = "auto",
                      settings: dict | None = None, crop: bool = False,
                      straighten: bool = True, look: str = "editorial",
                      ai: bool = False, ctx: Context | None = None) -> list:
    """edit_photo for several files, with the same defaults (no AI changes, no crop). Use one look
    and the same settings per occasion; a failing file is reported and the rest carry on. Every result has a `preview` file: LOOK at each, check faces
    and text, and show the user before replacing anything."""
    summaries, images = [], []
    for path in paths:
        try:
            summary, jpeg = await _work(ctx, "edit", path, output_dir, aspect, settings, crop,
                                        straighten, preview_limit=1000, look=look, ai=ai)
            if len(images) < MAX_BATCH_PREVIEWS:
                summary["preview_number"] = len(images) + 1
                images.append(Image(data=jpeg, format="jpeg"))
            summaries.append(summary)
        except Exception as e:  # one bad file must not stop the batch
            progress.log.exception("failed on %s", path)
            summaries.append({"source": path, "error": f"{type(e).__name__}: {e}"})
    failed = sum("error" in s for s in summaries)
    return [{"done": len(summaries) - failed, "failed": failed, "photos": summaries}, *images]


@mcp.resource("photo-studio://guide", mime_type="text/markdown")
def guide_resource() -> str:
    return guide_text()


@mcp.prompt()
def edit_photos_professionally(paths: str = "") -> str:
    """Edit the given photos carefully, checking the results."""
    target = f"these photos: {paths}" if paths else "the photos I point you to"
    return f"Edit {target} professionally with the photo-studio tools.\n\n{WORKFLOW}"


async def _serve_stdio():
    # Keep a private handle on the real stdout for the protocol, then point fd 1 at stderr so
    # that no library (Python or native) can corrupt the stream.
    protocol = io.TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    async with stdio_server(stdout=anyio.wrap_file(protocol)) as (read, write):
        server = mcp._mcp_server
        await server.run(read, write, server.create_initialization_options())


def serve(transport: str = "stdio", host: str = "127.0.0.1", port: int = 8000):
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if transport == "stdio":
        anyio.run(_serve_stdio)
        return
    mcp.settings.host, mcp.settings.port = host, port
    if host not in ("127.0.0.1", "localhost", "::1"):
        from mcp.server.transport_security import TransportSecuritySettings
        progress.log.warning(
            "listening on %s WITHOUT authentication: anyone who can reach this port can read "
            "photos and create files as you", host)
        mcp.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=False)
    anyio.run(mcp.run_streamable_http_async)
