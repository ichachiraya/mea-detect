# Shared helpers for the E1 shell scripts. Source this file; do not run it directly.

# e1_machine_name: label stored with every run so results from several machines can be merged.
# Uses $MACHINE_NAME if set, else the hostname; keeps only letters, digits, '-' and '_'.
e1_machine_name() {
  local name="${MACHINE_NAME:-$(hostname)}"
  printf '%s' "${name}" | tr -c 'A-Za-z0-9_-' '_'
}

# e1_resolve_python <repo_root>: set PYTHON_BIN to the interpreter that has torch + CUDA.
# Order: $PYTHON_BIN if already set, else the repo's .venv (Windows or Linux layout), else python3.
e1_resolve_python() {
  local root="$1" candidate
  if [[ -z "${PYTHON_BIN:-}" ]]; then
    for candidate in "${root}/.venv/Scripts/python.exe" "${root}/.venv/bin/python"; do
      if [[ -x "${candidate}" ]]; then
        PYTHON_BIN="${candidate}"
        break
      fi
    done
  fi
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  export PYTHON_BIN
}

# e1_python3_shim: the paper's scripts call `python3`. Only when `python3` on PATH is NOT the
# same interpreter as $PYTHON_BIN (typical on Windows: python3 is the Microsoft Store stub and
# a venv has no python3.exe) put a tiny `python3` shim first on PATH. Otherwise do nothing.
e1_python3_shim() {
  local want have shim_dir
  want="$("${PYTHON_BIN}" -c 'import sys; print(sys.prefix)' | tr -d '\r')"
  have="$(python3 -c 'import sys; print(sys.prefix)' 2>/dev/null | tr -d '\r' || true)"
  if [[ "${want}" == "${have}" ]]; then
    return 0
  fi
  shim_dir="$(mktemp -d)"
  printf '#!/usr/bin/env bash\nexec "%s" "$@"\n' "${PYTHON_BIN}" > "${shim_dir}/python3"
  chmod +x "${shim_dir}/python3"
  export PATH="${shim_dir}:${PATH}"
  echo "Note: python3 on PATH is not ${PYTHON_BIN}; using a shim (${shim_dir}/python3)."
}
