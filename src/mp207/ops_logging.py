
import json
import logging
import sys
from datetime import datetime, timezone

class JsonFormatter(logging.Formatter):

    def format(self, record):

        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            "logger": record.name
        }

        return json.dumps(log_data)

def configure_logging():

    logger = logging.getLogger("mp207")

    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:

        handler = logging.StreamHandler(sys.stdout)

        handler.setFormatter(JsonFormatter())

        logger.addHandler(handler)

    return logger