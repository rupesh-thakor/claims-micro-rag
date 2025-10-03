import re
import time
from contextlib import contextmanager

# Aadhaar: 12 digits, may have spaces or dashes
AADHAAR_RE = re.compile(r"\b(\d{4})[-\s]?(\d{4})[-\s]?(\d{4})\b")


def mask_aadhaar(text: str) -> str:
    """Mask Aadhaar numbers as XXXX-XXXX-last4."""
    def repl(m):
        return f"XXXX-XXXX-{m.group(3)[-4:]}"
    return AADHAAR_RE.sub(repl, text)


@contextmanager
def stopwatch():
    """Quick timer (returns elapsed ms)."""
    start = time.perf_counter_ns()

    def elapsed():
        return int((time.perf_counter_ns() - start) / 1_000_000)

    yield elapsed
