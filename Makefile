PY := $(shell command -v python3 2>/dev/null || command -v python)
check: ; $(PY) scripts/check.py
check-fast: ; $(PY) scripts/check.py --fast
fix: ; $(PY) scripts/check.py --fix
hooks: ; $(PY) scripts/check.py --install-hooks
list: ; $(PY) scripts/check.py --list
.PHONY: check check-fast fix hooks list
