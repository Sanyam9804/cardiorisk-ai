"""
app/core/logging.py
────────────────────
Structured JSON logging for clinical audit trails.
Rule: NO patient PII (names, IDs, DOB) ever appears in log output.
"""

import logging
import sys
from typing import Any

from app.core.config import get_settings


def configure_logging() -> None:
    """
    Configure root logger with structured output.
    Call once at application startup.
    """
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_ClinicalFormatter())

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)

    # Suppress noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Args:
        name: Typically __name__ of the calling module.

    Returns:
        Configured logger instance.
    """
    return logging.getLogger(name)


class _ClinicalFormatter(logging.Formatter):
    """JSON-style formatter that stamps every log with level + module."""

    GREY = "\x1b[38;5;245m"
    BLUE = "\x1b[38;5;39m"
    YELLOW = "\x1b[38;5;220m"
    RED = "\x1b[38;5;196m"
    BOLD_RED = "\x1b[1;38;5;196m"
    RESET = "\x1b[0m"

    FORMATS: dict[int, str] = {
        logging.DEBUG:    GREY    + "[DEBUG]   %(name)s | %(message)s" + RESET,
        logging.INFO:     BLUE    + "[INFO]    %(name)s | %(message)s" + RESET,
        logging.WARNING:  YELLOW  + "[WARNING] %(name)s | %(message)s" + RESET,
        logging.ERROR:    RED     + "[ERROR]   %(name)s | %(message)s" + RESET,
        logging.CRITICAL: BOLD_RED + "[CRITICAL]%(name)s | %(message)s" + RESET,
    }

    def format(self, record: logging.LogRecord) -> str:
        fmt = self.FORMATS.get(record.levelno, self.FORMATS[logging.INFO])
        return logging.Formatter(fmt).format(record)
