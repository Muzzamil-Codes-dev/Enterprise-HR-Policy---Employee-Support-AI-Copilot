# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
import logging


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    # One line per provider request is noise here.
    logging.getLogger("httpx").setLevel(logging.WARNING)
