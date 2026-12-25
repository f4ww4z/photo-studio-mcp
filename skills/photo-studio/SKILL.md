---
name: photo-studio
description: Enhance, sharpen faces in, straighten and crop photos with the photo-studio MCP server or CLI. Use when asked to improve, fix, edit, retouch or crop photographs.
---

# Editing photos with photo-studio

Use the `photo-studio` MCP tools. Without MCP, the same flow is
`photo-studio-mcp edit PHOTO... [-o DIR] [--set name=value]`.

1. `analyze_photo` each picture; tell the user about limits it reports (tiny or blurred faces).
2. `edit_photo`, or `edit_photos` with the same settings for one occasion.
3. Look at the preview (every result names a `preview` file) and open the saved file for
   close-ups. If you cannot view images, say so and ask the user to check.
4. Check that each face is still the same person, that text and screens are unchanged, and that
   the crop removed nothing that matters.
5. Retune one or two `settings` at a time and rerun; outputs are never overwritten.
6. Show the user the result before replacing, sending or publishing anything.

Rules: never invent face detail with generative tools (GFPGAN, CodeFormer, image generators),
and never retype or redraw on-screen text. Photos of people are private: do not upload them
anywhere. Call `photo_guide` for every setting, the crop rules and the limits.
