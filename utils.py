import time
import logging
from collections import defaultdict
from typing import Dict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# In-memory rate limit tracker: {client_ip: [timestamp, ...]}
_rate_limit_store: Dict[str, list] = defaultdict(list)

RATE_LIMIT_MAX = 10       # max requests
RATE_LIMIT_WINDOW = 60    # seconds


def is_rate_limited(client_ip: str) -> bool:
    """
    Sliding window rate limiter.
    Returns True if the client has exceeded RATE_LIMIT_MAX requests
    within the last RATE_LIMIT_WINDOW seconds.
    """
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW

    # Keep only timestamps within the current window
    _rate_limit_store[client_ip] = [
        ts for ts in _rate_limit_store[client_ip] if ts > window_start
    ]

    if len(_rate_limit_store[client_ip]) >= RATE_LIMIT_MAX:
        return True

    _rate_limit_store[client_ip].append(now)
    return False


def timer_ms() -> float:
    """Return current time in milliseconds."""
    return time.time() * 1000
