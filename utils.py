import re
import time
from contextlib import contextmanager

# Aadhaar regex: 12 digits with optional space or dash separators
AADHAAR_RE = re.compile(r"\b(\d{4})[-\s]?(\d{4})[-\s]?(\d{4})\b")


def mask_aadhaar(text: str) -> str:
    """
    Replace Aadhaar numbers with XXXX-XXXX-last4.
    This is a lightweight display redaction, not full validation.
    """
    def repl(m):
        last4 = m.group(3)[-4:]
        return f"XXXX-XXXX-{last4}"

    return AADHAAR_RE.sub(repl, text)


@contextmanager
def stopwatch():
    """
    Context manager to measure elapsed time in ms.
    Usage:
        with stopwatch() as ms:
            ... do work ...
        print(ms())  # elapsed in ms
    """
    start = time.perf_counter_ns()

    def elapsed():
        return int((time.perf_counter_ns() - start) / 1_000_000)

    yield elapsed
