---
name: photo-studio
description: Professionally edit photos - colour correction, dodge and burn, colour grading, face sharpening, straightening and cropping - with the photo-studio MCP server or CLI. Use when asked to improve, fix, edit, retouch or crop photographs.
---

# Editing photos with photo-studio

Use the `photo-studio` MCP tools. Without MCP, the same flow is
`photo-studio-mcp edit PHOTO... [-o DIR] [--look NAME] [--ai] [--crop] [--set name=value]`.

By default no AI model changes the picture and nothing is cropped. Pass `ai=true` (AI repair,
enlargement, face sharpening) or `crop=true` / an `aspect` only when the user asks for it.

1. `analyze_photo` each picture; tell the user about limits it reports (tiny or blurred faces).
2. Pick one look for the occasion: editorial (default, events and talks), natural, clean, warm or
   cinematic. If the user has not said, show them `compare_looks` for one photo. Then
   `edit_photo`, or `edit_photos` with the same look and settings.
3. Look at the preview (every result names a `preview` file) and open the saved file for
   close-ups. If you cannot view images, say so and ask the user to check.
4. Check that each face is still the same person, that text and screens are unchanged, and that
   a crop, if any, removed nothing that matters.
5. Judge like an editor, in this order: white balance, exposure, does the eye go to the people
   (`burn`, `dodge`), do colours compete (`chair_sat`, `floor_sat`), skin, then mood (`grade`).
   Retune one or two `settings` at a time and rerun; outputs are never overwritten.
6. Show the user the result before replacing, sending or publishing anything.

Rules: never invent face detail with generative tools (GFPGAN, CodeFormer, image generators),
and never retype or redraw on-screen text. Photos of people are private: do not upload them
anywhere. Call `photo_guide` for every setting, the crop rules and the limits.
