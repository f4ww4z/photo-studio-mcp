import json
import subprocess
import tomllib

import pytest
import yaml

from photo_studio_mcp import installers as ins


def fake_env(home, platform="linux", which=lambda name: None, run=None):
    return ins.Env(home, {"APPDATA": str(home / "AppData")}, platform, which, run)


def read(client, env):
    path = ins.CLIENTS[client].path(env)
    text = path.read_text(encoding="utf-8")
    return {"json": ins.parse_jsonc, "toml": tomllib.loads,
            "yaml": yaml.safe_load}[ins.CLIENTS[client].format](text)


EXISTING = {
    "json": '{\n  // my servers\n  "theme": "dark", // keep\n  "KEY": {\n    "other": '
            '{"command": "x", "args": ["a//b", "{"]}, // other\n  },\n}\n',
    "toml": '# mine\nmodel = "m"\n\n[mcp_servers.other]\ncommand = "x"  # keep\nargs = []\n',
    "yaml": "# mine\nGOOSE_MODEL: m\nextensions:\n  other:\n    cmd: x  # keep\n    args: []\n"
            "after: 1\n",
}


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
@pytest.mark.parametrize("client", ins.CLIENTS)
def test_fresh_install_and_idempotence(tmp_path, client, platform):
    env = fake_env(tmp_path, platform)
    path = ins.CLIENTS[client].path(env)
    assert path.is_relative_to(tmp_path)
    assert "added" in ins.install(client, env=env)
    first = path.read_bytes()
    assert "already installed" in ins.install(client, env=env)
    assert path.read_bytes() == first
    assert not list(path.parent.glob("*.bak-*"))
    assert ins.SOURCE in json.dumps(read(client, env))


@pytest.mark.parametrize("client", ins.CLIENTS)
def test_preserves_existing_content(tmp_path, client):
    env = fake_env(tmp_path)
    spec = ins.CLIENTS[client]
    path = spec.path(env)
    path.parent.mkdir(parents=True, exist_ok=True)
    original = EXISTING[spec.format]
    if spec.format == "json":
        original = original.replace("KEY", spec.key[0])
        if spec.key == ("mcp", "servers"):
            original = '{\n  // c\n  "mcp": {"servers": {"other": {"type": "local"}}}\n}\n'
    path.write_text(original, encoding="utf-8")
    before = read(client, env)
    ins.install(client, env=env)
    after = read(client, env)
    entry = ins._get(after, (*spec.key, ins.NAME))
    assert entry
    del ins._get(after, spec.key)[ins.NAME]
    assert after == before
    text = path.read_text(encoding="utf-8")
    for line in original.splitlines():
        if "//" in line or "#" in line:
            assert line.strip().rstrip(",") in text
    backups = list(path.parent.glob(path.name + ".bak-*"))
    assert [b.read_text(encoding="utf-8") for b in backups] == [original]


@pytest.mark.parametrize("client", ins.CLIENTS)
def test_updates_entry_but_keeps_user_keys(tmp_path, client):
    env = fake_env(tmp_path)
    ins.install(client, env=env)
    spec = ins.CLIENTS[client]
    path = spec.path(env)
    keys = (*spec.key, ins.NAME)
    data = read(client, env)
    custom = {**ins._get(data, keys), "cwd": "/somewhere"}
    path.write_text(ins.EDITORS[spec.format](path.read_text(encoding="utf-8"), keys, custom),
                    encoding="utf-8")
    assert "updated" in ins.install(client, env=env, direct=True)
    entry = ins._get(read(client, env), keys)
    assert entry["cwd"] == "/somewhere" and ins.SOURCE not in json.dumps(entry)
    assert "already installed" in ins.install(client, env=env, direct=True)


@pytest.mark.parametrize("client,broken", [
    ("cursor", '{"mcpServers": {'), ("cursor", "[1, 2]"), ("cursor", '{"a": tru e}'),
    ("cursor", '{"mcpServers": []}'), ("codex", "[mcp_servers\n"), ("goose", "a: [unclosed"),
    ("goose", "- a list\n"), ("goose", "extensions: {other: {cmd: x}}\n"),
    ("codex", 'mcp_servers = { other = { command = "x" } }\n'),
])
def test_refuses_what_it_cannot_edit(tmp_path, client, broken):
    env = fake_env(tmp_path)
    path = ins.CLIENTS[client].path(env)
    path.parent.mkdir(parents=True)
    path.write_text(broken, encoding="utf-8")
    with pytest.raises(ins.InstallError):
        ins.install(client, env=env)
    assert path.read_text(encoding="utf-8") == broken


@pytest.mark.parametrize("client", ins.CLIENTS)
def test_dry_run_changes_nothing(tmp_path, client):
    env = fake_env(tmp_path, which=lambda name: f"/bin/{name}")
    assert "dry run" in ins.install(client, dry_run=True, env=env)
    assert not list(tmp_path.iterdir())


def test_uses_the_harness_cli(tmp_path):
    calls = []
    env = fake_env(tmp_path, which=lambda name: f"/bin/{name}")

    def run(argv, **kwargs):
        calls.append(argv)
        ins.CLIENTS["codex"].path(env).parent.mkdir(parents=True, exist_ok=True)
        ins.CLIENTS["codex"].path(env).write_text(
            '[mcp_servers.photo-studio]\ncommand = "/bin/uvx"\n'
            f'args = ["--from", "{ins.SOURCE}", "photo-studio-mcp"]\n', encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    env.run = run
    ins.install("codex", env=env)
    assert calls[0][:5] == ["/bin/codex", "mcp", "add", "photo-studio", "--"]
    assert read("codex", env)["mcp_servers"]["photo-studio"]["tool_timeout_sec"] == 900


def test_failing_cli_falls_back_to_editing(tmp_path):
    env = fake_env(tmp_path, which=lambda name: f"/bin/{name}",
                   run=lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "nope"))
    message = ins.install("claude-code", env=env)
    assert "editing the file instead" in message
    assert read("claude-code", env)["mcpServers"]["photo-studio"]["type"] == "stdio"


def test_opencode_follows_the_existing_style(tmp_path):
    env = fake_env(tmp_path)
    path = ins.CLIENTS["opencode"].path(env)
    path.parent.mkdir(parents=True)
    path.write_text('{"mcp": {"old": {"type": "local", "command": ["x"]}}}', encoding="utf-8")
    ins.install("opencode", env=env)
    assert set(read("opencode", env)["mcp"]) == {"old", "photo-studio"}


def test_crlf_bom_and_symlink_survive(tmp_path):
    env = fake_env(tmp_path)
    path = ins.CLIENTS["cursor"].path(env)
    path.parent.mkdir(parents=True)
    real = tmp_path / "dotfiles.json"
    real.write_bytes('\ufeff{\r\n  "mcpServers": {}\r\n}\r\n'.encode())
    try:
        path.symlink_to(real)
    except OSError:
        pytest.skip("symlinks not available")
    ins.install("cursor", env=env)
    assert path.is_symlink()
    assert real.read_bytes().startswith(b"\xef\xbb\xbf{\r\n")


def test_env_values_are_not_printed(tmp_path):
    env = fake_env(tmp_path)
    path = ins.CLIENTS["cursor"].path(env)
    path.parent.mkdir(parents=True)
    path.write_text('{"mcpServers": {"photo-studio": {"command": "x", "env": {"T": "s3cret"}}}}',
                    encoding="utf-8")
    assert "s3cret" not in ins.install("cursor", env=env)


def test_generic_and_unknown(tmp_path):
    env = fake_env(tmp_path)
    assert json.loads(ins.install("generic", env=env))["mcpServers"]["photo-studio"]
    with pytest.raises(ins.InstallError, match="unknown client"):
        ins.install("nope", env=env)


def test_comments_survive_edits():
    from photo_studio_mcp import installers as ins
    assert "# note" in ins.edit_yaml("extensions: # note\n", ("extensions", "x"), {"a": 1})
    out = ins.edit_json("// keep me\n", ("mcpServers", "x"), {"a": 1})
    assert out.startswith("// keep me\n{")
