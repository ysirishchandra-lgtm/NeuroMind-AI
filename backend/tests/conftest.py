"""Pytest session configuration.

Pre-imports sklearn and numba before pytest's assertion-rewriting import hook
loads test modules, avoiding a known Windows/Python 3.11 numba.core binding
issue during test collection.
"""

import os

os.environ.setdefault("NUMBA_DISABLE_ERROR_MESSAGE_HIGHLIGHTING", "1")

import sklearn  # noqa: E402, F401
import numba  # noqa: E402, F401
import numba.core.cpu  # noqa: E402, F401
