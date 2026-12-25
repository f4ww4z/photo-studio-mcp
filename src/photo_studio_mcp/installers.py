"""Add the server to an agent harness's configuration without disturbing anything else.

Rules: back the file up first, keep every other entry (and comments), do nothing if already
installed, refuse files that cannot be parsed, say what changed.
"""
import copy
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

NAME = "photo-studio"
SOURCE = "git+https://github.com/f4ww4z/photo-studio-mcp"


class InstallError(Exception):
    pass


@dataclass
class Env:
    home: Path
    environ: dict
    platform: str      # sys.platform
    which: object = shutil.which
    run: object = subprocess.run

    @classmethod
    def current(cls):
        return cls(Path.home(), dict(os.environ), sys.platform)

    def var_path(self, name: str, default: Path) -> Path:
        value = self.environ.get(name)
        return Path(value) if value else default

    @property
    def appdata(self) -> Path:
        return self.var_path("APPDATA", self.home / "AppData" / "Roaming")

    @property
    def xdg(self) -> Path:
        return self.var_path("XDG_CONFIG_HOME", self.home / ".config")

    def app_dir(self, name: str) -> Path:
        """Per-user application data folder of an Electron-style app."""
        if self.platform == "win32":
            return self.appdata / name
        if self.platform == "darwin":
            return self.home / "Library" / "Application Support" / name
        return self.xdg / name


@dataclass
class Client:
    title: str
    path: object                 # Env -> Path
    format: str                  # json (comments allowed) | toml | yaml
    entry: object                # (command, args) -> (required keys, defaults)
    key: tuple = ("mcpServers",)
    cli: object = None           # (command, args, required) -> argv of the harness's own CLI
    note: str = ""


def _plain(command, args):
    return {"command": command, "args": args}, {}


def _stdio(command, args):
    return {"type": "stdio", "command": command, "args": args}, {}


def _opencode_path(env):
    base = env.xdg / "opencode"
    for name in ("opencode.jsonc", "opencode.json"):
        if (base / name).exists():
            return base / name
    return base / "opencode.json"


def _goose_path(env):
    if env.platform == "win32":
        return env.appdata / "Block" / "goose" / "config" / "config.yaml"
    return env.xdg / "goose" / "config.yaml"


def _zed_path(env):
    base = env.appdata / "Zed" if env.platform == "win32" else env.xdg / "zed"
    return base / "settings.json"


def _devin_path(env):
    base = env.appdata if env.platform == "win32" else env.home / ".config"
    return base / "devin" / "mcp_config.json"


CLIENTS = {
    "claude-code": Client(
        "Claude Code (user scope)",
        lambda e: e.var_path("CLAUDE_CONFIG_DIR", e.home) / ".claude.json", "json", _stdio,
        cli=lambda c, a, r: ["claude", "mcp", "add", "--scope", "user", NAME, "--", c, *a]),
    "claude-desktop": Client(
        "Claude Desktop", lambda e: e.app_dir("Claude") / "claude_desktop_config.json", "json",
        _plain, note="quit and reopen Claude Desktop"),
    "codex": Client(
        "Codex CLI", lambda e: e.var_path("CODEX_HOME", e.home / ".codex") / "config.toml", "toml",
        lambda c, a: ({"command": c, "args": a},
                      {"startup_timeout_sec": 120, "tool_timeout_sec": 900}),
        key=("mcp_servers",),
        cli=lambda c, a, r: ["codex", "mcp", "add", NAME, "--", c, *a]),
    "gemini": Client(
        "Gemini CLI (user scope)", lambda e: e.home / ".gemini" / "settings.json", "json", _plain,
        cli=lambda c, a, r: ["gemini", "mcp", "add", "--scope", "user", NAME, c, "--", *a]),
    "cursor": Client(
        "Cursor", lambda e: e.home / ".cursor" / "mcp.json", "json", _stdio),
    "vscode": Client(
        "VS Code (user profile)", lambda e: e.app_dir("Code") / "User" / "mcp.json", "json",
        _stdio, key=("servers",),
        cli=lambda c, a, r: ["code", "--add-mcp", json.dumps({"name": NAME, **r})]),
    "copilot": Client(
        "GitHub Copilot CLI",
        lambda e: e.var_path("COPILOT_HOME", e.home / ".copilot") / "mcp-config.json", "json",
        lambda c, a: ({"type": "local", "command": c, "args": a}, {"env": {}, "tools": ["*"]}),
        cli=lambda c, a, r: ["copilot", "mcp", "add", NAME, "--", c, *a]),
    "devin": Client(
        "Devin CLI / Devin Desktop (formerly Windsurf)", _devin_path, "json", _plain),
    "cline": Client(
        "Cline",
        lambda e: e.var_path("CLINE_MCP_SETTINGS_PATH",
                             e.home / ".cline" / "data" / "settings" / "cline_mcp_settings.json"),
        "json", _plain,
        cli=lambda c, a, r: ["cline", "mcp", "add", NAME, "--yes", "--", c, *a]),
    "zed": Client(
        "Zed", _zed_path, "json", lambda c, a: ({"command": c, "args": a}, {"env": {}}),
        key=("context_servers",)),
    "opencode": Client(
        "OpenCode", _opencode_path, "json",
        lambda c, a: ({"type": "local", "command": [c, *a]}, {}), key=("mcp", "servers")),
    "goose": Client(
        "Goose", _goose_path, "yaml",
        lambda c, a: ({"type": "stdio", "cmd": c, "args": a},
                      {"name": NAME, "enabled": True, "timeout": 900, "envs": {}}),
        key=("extensions",)),
}


def listing() -> str:
    env = Env.current()
    lines = [f"  {name:15} {c.title}\n  {'':15} {c.path(env)}" for name, c in CLIENTS.items()]
    return "\n".join(["clients for `photo-studio-mcp install <client>`:", *lines,
                      f"  {'generic':15} print a JSON snippet for any other MCP client"])


def server_command(env: Env, direct: bool = False, torch_backend: str | None = None):
    if direct:
        exe = env.which("photo-studio-mcp") or str(Path(sys.argv[0]).resolve())
        return exe, []
    args = ["--torch-backend", torch_backend] if torch_backend else []
    # an absolute path, because desktop apps often start without the shell's PATH
    return env.which("uvx") or "uvx", [*args, "--from", SOURCE, "photo-studio-mcp"]


# --- reading -------------------------------------------------------------------------------

_TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/|[{}\[\],:]|[^\s{}\[\],:"/]+|\s+|.',
                    re.S)


def _tokens(text: str):
    """(start, token) without whitespace and comments."""
    return [(m.start(), m.group()) for m in _TOKEN.finditer(text)
            if not m.group()[0].isspace() and not m.group().startswith(("//", "/*"))]


def parse_jsonc(text: str):
    """JSON with // and /* */ comments and trailing commas."""
    tokens = [t for _, t in _tokens(text)]
    kept = [t for i, t in enumerate(tokens)
            if not (t == "," and i + 1 < len(tokens) and tokens[i + 1] in ("}", "]"))]
    out = ""
    for t in kept:  # a space keeps two bare words apart, so junk stays junk
        out += t + " "
    return json.loads(out) if out else {}


def parse(text: str, fmt: str, path: Path):
    try:
        if fmt == "json":
            data = parse_jsonc(text)
        elif fmt == "toml":
            data = tomllib.loads(text)
        else:
            import yaml
            data = yaml.safe_load(text)
            data = {} if data is None else data
        if not isinstance(data, dict):
            raise ValueError("the top level is not a table/object")
    except Exception as e:
        raise InstallError(f"cannot parse {path}, so it was left untouched: {e}") from None
    return data


# --- editing text ---------------------------------------------------------------------------

def _indented(value, indent: str, unit: str) -> str:
    return json.dumps(value, indent=unit, ensure_ascii=False).replace("\n", "\n" + indent)


def _line_indent(text: str, position: int) -> str:
    start = text.rfind("\n", 0, position) + 1
    return text[start:len(text) - len(text[start:].lstrip(" \t"))]


def edit_json(text: str, path: tuple, value) -> str:
    """Set data[path...] = value in JSON(C) text, leaving everything else byte for byte."""
    if not _tokens(text):
        for key in reversed(path):
            value = {key: value}
        comments = text.rstrip() + "\n" if text.strip() else ""
        return comments + json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    tokens = _tokens(text)
    found = re.search(r"\n([ \t]+)\S", text)
    unit = found.group(1) if found else "  "

    def node(i):
        """(start, end, members or None, next index, index of last value token)"""
        start, token = tokens[i]
        if token not in "{[" or len(token) != 1:
            return start, start + len(token), None, i + 1
        members, close = {}, "}" if token == "{" else "]"
        i += 1
        while tokens[i][1] != close:
            if close == "}":
                key_at, key = tokens[i]
                child = node(i + 2)
                members[json.loads(key)] = (key_at, child)
            else:
                child = node(i)
            i = child[3]
            if tokens[i][1] == ",":
                i += 1
        end = tokens[i][0] + 1
        return start, end, members if close == "}" else None, i + 1

    here = node(0)
    for depth, key in enumerate(path):
        start, end, members, _ = here
        if members is None:
            raise InstallError(f"'{'.'.join(path[:depth]) or 'the top level'}' is not an object")
        if key in members:
            here = members[key][1]
            continue
        for k in reversed(path[depth + 1:]):
            value = {k: value}
        member = lambda ind: f"{json.dumps(key)}: {_indented(value, ind, unit)}"
        if not members:
            close_indent = _line_indent(text, start)
            ind = close_indent + unit
            inner = text[start + 1:end - 1].rstrip()
            return (text[:start + 1] + inner + f"\n{ind}{member(ind)}\n{close_indent}"
                    + text[end - 1:])
        key_at, last = list(members.values())[-1]
        ind = _line_indent(text, key_at) if "\n" in text[start:key_at] else \
            _line_indent(text, start) + unit
        after = last[1]
        comma = next((p for p, t in tokens if p >= after), None)
        has_comma = text[comma] == ","
        if has_comma:
            after = comma + 1
        # keep a comment at the end of the previous line where it is
        line_end = text.find("\n", after)
        if line_end == -1 or not re.fullmatch(r"[ \t\r]*(//.*?|/\*.*?\*/[ \t\r]*)?",
                                              text[after:line_end]):
            line_end = after
        elif text[line_end - 1] == "\r":
            line_end -= 1
        return (text[:after] + ("" if has_comma else ",") + text[after:line_end]
                + f"\n{ind}{member(ind)}" + ("," if has_comma else "") + text[line_end:])
    start, end, _, _ = here
    return text[:start] + _indented(value, _line_indent(text, start), unit) + text[end:]


def _toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml, value)) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {_toml(v)}" for k, v in value.items()) + " }"
    raise InstallError(f"cannot write {type(value).__name__} to TOML")


def edit_toml(text: str, path: tuple, value: dict) -> str:
    table = ".".join(path)
    q = lambda k: rf"""\s*(?:{re.escape(k)}|"{re.escape(k)}"|'{re.escape(k)}')\s*"""
    head = r"^\s*\[" + r"\.".join(map(q, path))
    lines = text.splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if re.match(head + r"\]\s*(#.*)?$", l)), None)
    subtables = {m.group(1).strip().strip("\"'") for l in lines
                 if (m := re.match(head + r"\.([^\]]+)\]", l))}
    block = [f"{k} = {_toml(v)}\n" for k, v in value.items() if k not in subtables]
    if start is None:
        gap = "" if not text else ("\n" if text.endswith("\n") else "\n\n")
        return f"{text}{gap}[{table}]\n" + "".join(block)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
               len(lines))
    body = lines[start + 1:end]
    keep = [l for l in body if l.lstrip().startswith("#") or not l.strip()]
    if not lines[start].endswith("\n"):
        lines[start] += "\n"
    return "".join(lines[:start + 1] + block + keep + lines[end:])


def edit_yaml(text: str, path: tuple, value: dict) -> str:
    """Set <section>.<name> in block-style YAML without rewriting the rest."""
    import yaml
    section, name = path
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    at = next((i for i, l in enumerate(lines)
               if re.match(rf"{section}:[ \t]*(\{{\}}|~|null)?[ \t]*(#.*)?$", l.rstrip("\r\n"))),
              None)
    if at is None:
        if re.search(rf"^[\"']?{section}[\"']?\s*:", text, re.M):
            raise InstallError(f"'{section}' is written in a style this installer cannot edit")
        lines.append(f"{section}:\n")
        at = len(lines) - 1
    comment = re.search(r"[ \t]+#.*$", lines[at].rstrip("\r\n"))
    lines[at] = f"{section}:{comment.group() if comment else ''}\n"
    end = at + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][0] in " #"):
        end += 1
    body = lines[at + 1:end]
    indent = next((len(l) - len(l.lstrip(" ")) for l in body
                   if l.strip() and not l.lstrip().startswith("#")), 2)
    entry = re.compile(rf"^ {{{indent}}}[\"']?{re.escape(name)}[\"']?\s*:")
    old = next((i for i, l in enumerate(body) if entry.match(l)), None)
    if old is not None:
        stop = old + 1
        while stop < len(body) and (not body[stop].strip()
                                    or len(body[stop]) - len(body[stop].lstrip(" ")) > indent):
            stop += 1
        del body[old:stop]
    else:
        old = 0
    block = yaml.safe_dump({name: value}, sort_keys=False, default_flow_style=False, width=1000,
                           allow_unicode=True)
    body[old:old] = [" " * indent + l for l in block.splitlines(keepends=True)]
    return "".join(lines[:at + 1] + body + lines[end:])


EDITORS = {"json": edit_json, "toml": edit_toml, "yaml": edit_yaml}


# --- files ----------------------------------------------------------------------------------

def _read(path: Path) -> str:
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError) as e:
        raise InstallError(f"cannot read {path}: {e}") from None


def backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    stamp, n = time.strftime("%Y%m%d-%H%M%S"), 1
    while True:
        target = path.with_name(f"{path.name}.bak-{stamp}" + (f"-{n}" if n > 1 else ""))
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            n += 1
            continue
        with os.fdopen(fd, "wb") as f:
            f.write(path.read_bytes())
        return target


def _write(path: Path, text: str) -> None:
    """Atomic replace that keeps symlinks (dotfile setups) and permissions."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.chmod(temp, mode)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _get(data: dict, keys: tuple):
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data


def _set(data: dict, keys: tuple, value) -> dict:
    out = copy.deepcopy(data)
    here = out
    for key in keys[:-1]:
        if here.get(key) is None:
            here[key] = {}
        here = here[key]
        if not isinstance(here, dict):
            raise InstallError(f"'{key}' is not an object in this file")
    here[keys[-1]] = value
    return out


def _shown(entry: dict) -> str:
    safe = copy.deepcopy(entry)
    for k in ("env", "envs"):
        if isinstance(safe.get(k), dict):
            safe[k] = {name: "***" for name in safe[k]}
    return json.dumps({NAME: safe}, indent=2)


def snippet(command: str, args: list) -> str:
    return json.dumps({"mcpServers": {NAME: {"command": command, "args": args}}}, indent=2)


def _plan(client: Client, env: Env, command: str, args: list):
    """Current file contents and what the entry should become."""
    path = client.path(env)
    text = _read(path).removeprefix("\ufeff")
    data = parse(text, client.format, path)
    key = client.key
    # OpenCode 1.x files list servers directly under "mcp"; follow the style already there
    if key == ("mcp", "servers"):
        section = data.get("mcp")
        if isinstance(section, dict) and section and "servers" not in section:
            key = ("mcp",)
    existing = _get(data, (*key, NAME))
    required, defaults = client.entry(command, args)
    if existing is not None and not isinstance(existing, dict):
        raise InstallError(f"{path} has an unexpected '{NAME}' entry; left untouched")
    done = existing is not None and all(existing.get(k) == v for k, v in required.items())
    entry = {**defaults, **(existing or {}), **required}
    return path, data, (*key, NAME), existing, required, entry, done


def install(name: str, dry_run: bool = False, direct: bool = False,
            torch_backend: str | None = None, env: Env | None = None) -> str:
    env = env or Env.current()
    command, args = server_command(env, direct, torch_backend)
    if name == "generic":
        return snippet(command, args)
    if name not in CLIENTS:
        raise InstallError(f"unknown client '{name}'; choose one of: "
                           f"{', '.join(CLIENTS)}, generic")
    client = CLIENTS[name]
    path, data, keys, existing, required, entry, done = _plan(client, env, command, args)
    if done:
        return f"{client.title}: already installed in {path}; nothing changed"
    verb = "update" if existing else "add"
    argv = None
    # the harness's own CLI for new entries; updates are edited here to keep the user's keys
    if client.cli and existing is None:
        argv = client.cli(command, args, required)
        exe = env.which(argv[0])
        # Windows .cmd shims mangle the JSON argument of `code --add-mcp`
        argv = [exe, *argv[1:]] if exe and not (name == "vscode" and env.platform == "win32") \
            else None
    if dry_run:
        how = f"would run: {subprocess.list2cmdline(argv)}" if argv else f"would {verb} in {path}:"
        return f"{client.title} (dry run, nothing changed)\n{how}\n{_shown(entry)}"

    saved = backup(path)
    done_word = "updated" if verb == "update" else "added"
    lines = [f"{client.title}: {done_word} '{NAME}' in {path}"]
    if saved:
        lines.append(f"backup of the previous file: {saved}")
    if argv:
        env_vars = {**env.environ, "HOME": str(env.home)}
        try:
            result = env.run(argv, capture_output=True, text=True, env=env_vars, timeout=120)
            failed = result.returncode != 0 and (result.stderr or result.stdout).strip()[-300:]
        except (OSError, subprocess.SubprocessError) as e:
            failed = str(e)
        if failed:
            lines.append(f"`{argv[0]}` failed, editing the file instead: {failed}")
        else:
            lines.append(f"used: {subprocess.list2cmdline(argv)}")

    # read again (a CLI may just have written it), then make sure the entry is complete
    path, data, keys, existing, required, entry, done = _plan(client, env, command, args)
    if existing != entry:
        text = _read(path)
        bom = "\ufeff" if text.startswith("\ufeff") else ""
        new = EDITORS[client.format](text.removeprefix("\ufeff"), keys, entry)
        if parse(new, client.format, path) != _set(data, keys, entry):
            raise InstallError(
                f"could not edit {path} without disturbing other entries; left untouched. "
                f"Add this yourself:\n{_shown(entry)}")
        _write(path, bom + new)
    lines.append(_shown(entry))
    if client.note:
        lines.append(client.note)
    return "\n".join(lines)
