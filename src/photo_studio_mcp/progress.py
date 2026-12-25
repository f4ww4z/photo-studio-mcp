"""Progress messages: always logged to stderr, and forwarded to the MCP client when asked."""
import contextvars
import logging

log = logging.getLogger("photo_studio_mcp")
sink: contextvars.ContextVar = contextvars.ContextVar("progress_sink", default=None)


def report(message: str) -> None:
    log.info(message)
    send = sink.get()
    if send:
        try:
            send(message)
        except Exception:  # a client that went away must not break the edit
            log.debug("could not send progress", exc_info=True)
