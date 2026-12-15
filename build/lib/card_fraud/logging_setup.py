import logging
import sys


def setup_logging(level="INFO"):
    """Configure logging once, to stdout (collected by Docker)."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
