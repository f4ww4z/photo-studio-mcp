# photo-studio-mcp

An MCP server that improves photos of people and rooms on your own machine:

- professional editing order: colour correction, exposure, dodge and burn, colour grade, output
  sharpening, each applied per area (walls, people, screens, furniture)
- automatic dodge and burn: the background is darkened and people lifted, with masks that
  follow each person's real outline (big photos are looked at again in close-ups)
- five colour grading looks: editorial, natural, clean, warm, cinematic
- **by default no AI model changes your picture and nothing is cropped**; AI only finds the people,
  walls and screens so that each area gets the right edit
- optional (`ai=true`): AI repair, enlargement, and face sharpening that is kept only if a face
  recogniser still sees the same person
- optional (`crop=true`): rule-based crop and straighten that explains every decision
- never overwrites a file; photos are never uploaded anywhere

No generative face restoration is used, so no facial features are invented. Detected
screens and posters keep their original pixels, so slide text is not garbled; check small or
unusual text yourself.

## Quick install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[git](https://git-scm.com/downloads). Download everything
first: a harness gives a server only seconds to start, far too little for a first download.

```sh
uvx --from git+https://github.com/f4ww4z/photo-studio-mcp photo-studio-mcp setup
uvx --from git+https://github.com/f4ww4z/photo-studio-mcp photo-studio-mcp install claude-code
```

Replace `claude-code` with your client (`install --list` shows them). Add `--dry-run` to see
the change without making it. Or add it to Claude Code by hand:

```sh
claude mcp add --scope user photo-studio -- uvx --from git+https://github.com/f4ww4z/photo-studio-mcp photo-studio-mcp
```

### Size

Measured on Linux x86_64 with an NVIDIA GPU:

| | download | on disk |
|---|---|---|
| Python packages (CUDA build of PyTorch) | about 3.3 GB | 6.4 GB (uv cache) |
| Seven model weights | 0.69 GB | 0.69 GB |
| Mask2Former (Hugging Face cache) | 0.87 GB | 0.87 GB |
| **total** | **about 4.9 GB** | **about 8.0 GB** |

CPU and Apple Silicon builds of PyTorch are much smaller (not measured).

### Platforms

| platform | device | status |
|---|---|---|
| Linux, NVIDIA | CUDA | tested (RTX 4070 Ti, 12 GB) |
| Linux, no GPU | CPU | tested with `PHOTO_STUDIO_DEVICE=cpu` |
| macOS, Apple Silicon | MPS, falling back to CPU | **untested**; dependencies resolve |
| macOS, Intel | - | not supported (no current PyTorch builds) |
| Windows | CPU by default | **untested**; dependencies resolve |

- Windows with an NVIDIA GPU: PyPI ships a CPU build of PyTorch there. Use
  `uvx --torch-backend=auto --from ...` for `setup`, and `install <client> --torch-backend auto`.
- Older NVIDIA drivers on Linux: the same option picks a matching CUDA build.
- `PHOTO_STUDIO_DEVICE=cpu|cuda|mps` forces a device.
- Weights live in `~/.local/share/photo-editor/weights`; set `PHOTO_STUDIO_HOME` to move them.
  Those seven files are checked against pinned SHA-256 sums; Mask2Former is pinned to a
  Hugging Face commit.

Python 3.11 to 3.14.

## Clients

`install` backs the file up, keeps every other entry and comment, does nothing when already
installed, and refuses files it cannot parse. It uses the client's own command for a new entry
when there is one. The paths below are for Linux; `install --list` shows yours.

| client | `install` name | config file | tested how |
|---|---|---|---|
| Claude Code | `claude-code` | `~/.claude.json` | installed and connected (temporary HOME) |
| OpenCode 1.18 | `opencode` | `~/.config/opencode/opencode.json(c)` | installed and connected (temporary HOME) |
| VS Code / Copilot Chat | `vscode` | user-profile `mcp.json` | `code --add-mcp` format checked; connection not tried |
| Claude Desktop | `claude-desktop` | `claude_desktop_config.json` | documented format only |
| Codex CLI | `codex` | `~/.codex/config.toml` | documented format only |
| Gemini CLI | `gemini` | `~/.gemini/settings.json` | documented format only |
| Cursor | `cursor` | `~/.cursor/mcp.json` | documented format only |
| GitHub Copilot CLI | `copilot` | `~/.copilot/mcp-config.json` | documented format only |
| Devin CLI / Desktop (formerly Windsurf) | `devin` | `~/.config/devin/mcp_config.json` | documented format only |
| Cline | `cline` | `~/.cline/data/settings/cline_mcp_settings.json` | documented format only |
| Zed | `zed` | `~/.config/zed/settings.json` | documented format only |
| Goose | `goose` | `~/.config/goose/config.yaml` | documented format only |
| Windsurf (legacy Cascade) | none | `~/.codeium/windsurf/mcp_config.json` | **untested snippet** |
| anything else | `generic` | prints JSON | stdio and HTTP tested with the MCP Python client |

"Documented format only" means the installer is unit-tested against the client's documented
schema but has not been run with the client itself. Desktop apps may need a restart.

### Manual configuration

Below, `ARGS` stands for
`"--from", "git+https://github.com/f4ww4z/photo-studio-mcp", "photo-studio-mcp"`.
If a desktop app cannot find `uvx`, use its full path (`which uvx` / `where uvx`).

<details><summary>Claude Desktop, Cursor, Gemini CLI, Devin, Cline, and most others</summary>

```json
{ "mcpServers": { "photo-studio": { "command": "uvx", "args": [ARGS] } } }
```
</details>

<details><summary>VS Code</summary>

```json
{ "servers": { "photo-studio": { "type": "stdio", "command": "uvx", "args": [ARGS] } } }
```
</details>

<details><summary>Codex CLI</summary>

```toml
[mcp_servers.photo-studio]
command = "uvx"
args = [ARGS]
startup_timeout_sec = 120
tool_timeout_sec = 900
```

The default 60 s tool timeout is too short for CPU runs.
</details>

<details><summary>GitHub Copilot CLI</summary>

```json
{ "mcpServers": { "photo-studio": { "type": "local", "command": "uvx", "args": [ARGS], "tools": ["*"] } } }
```
</details>

<details><summary>Zed</summary>

```json
{ "context_servers": { "photo-studio": { "command": "uvx", "args": [ARGS], "env": {} } } }
```

Zed limits how long a tool may run (60 s by default); slow machines need a higher limit.
</details>

<details><summary>OpenCode</summary>

```json
{ "mcp": { "servers": { "photo-studio": { "type": "local", "command": ["uvx", ARGS] } } } }
```
</details>

<details><summary>Goose</summary>

```yaml
extensions:
  photo-studio:
    name: photo-studio
    type: stdio
    enabled: true
    cmd: uvx
    args: ["--from", "git+https://github.com/f4ww4z/photo-studio-mcp", "photo-studio-mcp"]
    timeout: 900
```
</details>

<details><summary>Windsurf (legacy Cascade agent, untested)</summary>

Current documentation no longer describes this file, so there is no installer.

```json
{ "mcpServers": { "photo-studio": { "command": "uvx", "args": [ARGS] } } }
```
</details>

### Teaching the agent

The essential workflow is in the server instructions and in every tool description, and
`photo_guide` returns the full guide. There is also an `edit_photos_professionally` prompt and a
`photo-studio://guide` resource. For harnesses with skills, copy
[`skills/photo-studio`](skills/photo-studio/SKILL.md) into the skills folder (for Claude Code,
`~/.claude/skills/`). [`AGENTS.md`](AGENTS.md) covers harnesses that read that file.

## Tools

| tool | what it does |
|---|---|
| `photo_guide` | how to edit well: flow, settings, crop rules, limits |
| `analyze_photo(path)` | size, areas, faces, cast and exposure, recommended settings, warnings |
| `enhance_photo(path, output_dir, sharpen_faces, settings, look, ai)` | enhance, never cropped |
| `compare_looks(path, output_dir, settings, ai)` | one sheet with the photo in every look, to choose from |
| `crop_photo(path, aspect, straighten, output_dir)` | crop and straighten only |
| `edit_photo(path, output_dir, aspect, settings, crop, straighten, look, ai)` | enhance; crop if asked |
| `edit_photos(paths, ...)` | the same for a batch; one failure does not stop the rest |

`ai` and `crop` are off by default. Naming an `aspect` also turns cropping on.

Aspects: `auto`, `original`, `1:1`, `4:5`, `3:2`, `16:9`, `9:16`. Output goes to an `enhanced`
folder next to the source unless `output_dir` is given; names get `-2`, `-3` rather than
replacing anything. Editing tools return a summary, a before/after preview image, and the
preview's file path for clients that cannot show images. Long calls send MCP progress
notifications when the client asks for them.

## Command line

```sh
photo-studio-mcp                      # MCP server over stdio
photo-studio-mcp --transport http --port 8000   # http://127.0.0.1:8000/mcp
photo-studio-mcp setup                # download all models
photo-studio-mcp doctor               # device, models, versions
photo-studio-mcp edit a.jpg b.jpg -o out --look warm --set contrast=0.3
photo-studio-mcp edit a.jpg --ai --crop           # AI enhancement and auto-crop (both off by default)
photo-studio-mcp install <client> [--dry-run]
```

(Prefix with `uvx --from git+https://github.com/f4ww4z/photo-studio-mcp` unless you installed it
with `uv tool install`; in that case `install --direct` points clients at the installed program.)

The HTTP transport has **no authentication** and can read and create files as you. It listens on
127.0.0.1 only. `--host` can change that; do so only on a network you fully trust.

## Speed

With `ai=true`, per photo of about 1.2 MP on an RTX 4070 Ti with 5 to 19 faces: 5 to 13 s, models warm after
the first. A 12 MP photo took 48 s and peaked at 7 GB of VRAM. CPU: one 1.2 MP photo
with 18 faces took 50 s on a 16-thread desktop processor.

## Models and licences

Weights are downloaded from their publishers and are not part of this repository. Licences are
as stated on each source page when checked; verify them for your use, especially commercial.

Only YuNet and Mask2Former are used by default; the others need `ai=true`.

| model | used for | licence |
|---|---|---|
| [FBCNN](https://github.com/jiaxi-jiang/FBCNN) | JPEG artefact removal | Apache-2.0 (repository; no separate statement for the weights) |
| [SCUNet](https://github.com/cszn/SCUNet), weights from [KAIR](https://github.com/cszn/KAIR) releases | denoising | code Apache-2.0 / MIT; **weights unconfirmed** |
| [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN) | upscaling | BSD-3-Clause (repository) |
| [SwinIR real-world PSNR](https://github.com/JingyunLiang/SwinIR) | face sharpening | Apache-2.0 (repository) |
| [4xFaceUpDAT](https://huggingface.co/Phips/4xFaceUpDAT) by Philip Hofmann | face sharpening | CC BY 4.0 |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | face detection | MIT |
| [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | identity check | Apache-2.0 |
| [Mask2Former Swin-L ADE20k](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic) | areas | model card says "other"; **unconfirmed** |

This project's own code is MIT licensed.

## Limits

- It cannot recover detail that is gone. Faces under about 40 px look crisp at normal
  size but not when zoomed in; motion blur and missed focus stay.
- The identity check is a safety net, not proof. Look at the faces.
- The face detector can miss turned faces and can mistake an object for a face.
- The cropper knows faces and broad areas, not meaning: check that nothing important went.
- Tuned on indoor group and event photos; other scenes may need other settings.
- Without `ai=true` soft faces stay soft.
- Faces over 400 px high are not sharpened. Sources over 24 MP are reduced first.
- Output is JPEG without the camera's metadata (date, location).

## Development

```sh
uv venv && uv pip install -e ".[test]"
uv run --no-project pytest                                   # no GPU or weights needed
PHOTO_STUDIO_TEST_PHOTOS=/some/folder uv run --no-project pytest -m gpu
```
