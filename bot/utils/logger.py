import logging
import logging.handlers
from pathlib import Path


def setup_logging(level: str = "INFO") -> None:
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)-30s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Console
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # Rotating file — 5 MB per file, keep 10
    fh = logging.handlers.RotatingFileHandler(
        logs_dir / "lunartrader.log", maxBytes=5 * 1024 * 1024, backupCount=10
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)
