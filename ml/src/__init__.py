import sys

# Windows consoles default to cp1252; reports contain ✓, Δ, µ.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
