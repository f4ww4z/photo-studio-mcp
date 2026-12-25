"""Command line. Without a subcommand it is the MCP server."""
import argparse
import json
import platform
import sys
from importlib import metadata

from . import __version__, installers


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="photo-studio-mcp",
        description="Photo enhancement MCP server. With no command it serves MCP over stdio.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1", help="http only (default: %(default)s)")
    p.add_argument("--port", type=int, default=8000, help="http only (default: %(default)s)")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("setup", help="download all models now")
    sub.add_parser("doctor", help="show device, models and versions")
    edit = sub.add_parser("edit", help="edit photos without an agent")
    edit.add_argument("photos", nargs="+")
    edit.add_argument("-o", "--output-dir")
    edit.add_argument("--ai", action="store_true",
                      help="also use AI repair, enlargement and face sharpening")
    edit.add_argument("--aspect", default="auto", help="crop to this shape, e.g. 4:5")
    edit.add_argument("--look", default="editorial",
                      help="editorial, natural, clean, warm or cinematic")
    edit.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    edit.add_argument("--crop", action=argparse.BooleanOptionalAction, default=False,
                      help="also save a cropped and straightened copy")
    edit.add_argument("--no-straighten", action="store_true")
    install = sub.add_parser("install", help="add this server to an agent's configuration")
    install.add_argument("client", nargs="?")
    install.add_argument("--list", action="store_true", help="show supported clients")
    install.add_argument("--dry-run", action="store_true", help="change nothing")
    install.add_argument("--direct", action="store_true",
                         help="run the installed photo-studio-mcp instead of going through uvx")
    install.add_argument("--torch-backend", metavar="BACKEND",
                         help="pass --torch-backend to uvx, e.g. auto (CUDA on Windows)")
    return p


def doctor() -> int:
    from . import models
    print(f"photo-studio-mcp {__version__}")
    print(f"python {platform.python_version()} on {platform.platform()}")
    for name in ("mcp", "torch", "torchvision", "transformers", "spandrel",
                 "opencv-python-headless", "numpy", "pillow"):
        try:
            print(f"  {name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"  {name} MISSING")
    try:
        import torch
        device = models.device()
        extra = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
        print(f"device: {device}{extra}")
    except Exception as e:  # report, whatever is broken
        print(f"torch does not load: {e}")
        return 1
    print(f"weights in {models.weights_dir()}:")
    missing = 0
    for name in models.WEIGHTS:
        path = models.weights_dir() / name
        present = path.exists()
        missing += not present
        size = f"{path.stat().st_size / 1e6:.0f} MB" if present else "missing"
        print(f"  {name}: {size}")
    cached = models.segmenter_cached()
    missing += not cached
    print(f"  {models.SEGMENTER}: {'cached' if cached else 'missing'} (Hugging Face cache)")
    if missing:
        print("run `photo-studio-mcp setup` to download what is missing")
    return 0


def edit(args) -> int:
    from . import pipeline
    try:
        settings = {k: float(v) for k, v in (s.split("=", 1) for s in args.set)} or None
    except ValueError:
        print("--set needs NAME=NUMBER", file=sys.stderr)
        return 2
    failed = 0
    for photo in args.photos:
        try:
            summary, _ = pipeline.edit(photo, args.output_dir, args.aspect, settings,
                                       args.crop, not args.no_straighten, look=args.look,
                                       ai=args.ai)
            print(json.dumps(summary, indent=2))
        except Exception as e:  # keep going with the others
            failed += 1
            print(f"{photo}: {type(e).__name__}: {e}", file=sys.stderr)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> None:
    p = parser()
    args = p.parse_args(argv)
    if args.command is None:
        from . import server
        server.serve(args.transport, args.host, args.port)
        return
    if args.command != "install":
        import logging
        logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    if args.command == "setup":
        from . import models
        models.fetch_all()
        print("all models are present")
    elif args.command == "doctor":
        sys.exit(doctor())
    elif args.command == "edit":
        sys.exit(edit(args))
    elif args.list:
        print(installers.listing())
    elif not args.client:
        p.error("install needs a client name, or --list")
    else:
        try:
            print(installers.install(args.client, dry_run=args.dry_run, direct=args.direct,
                                     torch_backend=args.torch_backend))
        except installers.InstallError as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
