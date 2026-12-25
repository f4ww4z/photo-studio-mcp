# AGENTS.md

## Using photo-studio to edit photos

Follow [skills/photo-studio/SKILL.md](skills/photo-studio/SKILL.md): analyse, edit, look at the
preview, check faces and text, retune, show the user before replacing anything. Never invent face
detail with generative tools and never redraw on-screen text.

## Working on this repository

- Install: `uv venv && uv pip install -e ".[test]"`
- Test (no GPU or weights needed): `uv run --no-project pytest`
- Real models: `PHOTO_STUDIO_TEST_PHOTOS=/folder/of/photos pytest -m gpu`
- Keep `server.py`, `cli.py` and `installers.py` free of heavy imports, so the server answers
  `initialize` quickly.
- Never write to stdout from the server: it carries the protocol.
- The grading constants in `grade.py` were tuned by eye; do not change the look casually.
- Never commit photos, weights, personal details or local paths.
