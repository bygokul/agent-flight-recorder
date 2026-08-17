"""Injected into a recorded subprocess via PYTHONPATH.

Python imports `sitecustomize` during interpreter startup, before any user
code runs — which is the only way to patch HTTP libraries in a process we do
not control. `afr record -- <cmd>` prepends this directory to PYTHONPATH and
sets FLIGHTREC_CASSETTE; without that variable this file does nothing at all,
so leaving the directory on PYTHONPATH is harmless.

Everything here is defensive: a recorder that crashes the program it is
recording is worse than no recorder. Any failure degrades to running the
agent unrecorded, with a warning on stderr.
"""

import os
import sys

# Chain to a sitecustomize the user already had, since we shadow it by being
# first on PYTHONPATH.
try:  # pragma: no cover - environment-dependent
    _here = os.path.dirname(os.path.abspath(__file__))
    _rest = [p for p in sys.path if os.path.abspath(p) != _here]
    _saved, sys.path = sys.path, _rest
    try:
        import sitecustomize  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        pass
    finally:
        sys.path = _saved
except Exception:  # pragma: no cover
    pass

if os.environ.get("FLIGHTREC_CASSETTE"):
    try:
        from flightrec.record import install_from_env

        install_from_env()
    except Exception as exc:  # pragma: no cover - never break the child process
        print(f"[flightrec] recording disabled: {exc}", file=sys.stderr)
