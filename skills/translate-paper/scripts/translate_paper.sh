#!/usr/bin/env bash
set -euo pipefail

resolve_script_path() {
  local target="$1"
  while [ -L "$target" ]; do
    local dir
    dir="$(cd -P "$(dirname "$target")" && pwd)"
    target="$(readlink "$target")"
    [[ "$target" != /* ]] && target="${dir}/${target}"
  done
  local final_dir
  final_dir="$(cd -P "$(dirname "$target")" && pwd)"
  printf '%s/%s\n' "$final_dir" "$(basename "$target")"
}

SCRIPT_REAL="$(resolve_script_path "$0")"
SCRIPT_DIR="$(dirname "$SCRIPT_REAL")"
SKILL_DIR="$(cd -P "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${TRANSLATE_PAPER_ROOT:-$(cd -P "${SKILL_DIR}/../.." && pwd)}"

if [ ! -f "${REPO_ROOT}/translate_pdf_parallel.py" ]; then
  echo "error: translate_pdf_parallel.py not found under REPO_ROOT=${REPO_ROOT}; set TRANSLATE_PAPER_ROOT" >&2
  exit 1
fi
if [ ! -d "${REPO_ROOT}/vendor" ]; then
  echo "error: vendored PyMuPDF directory not found under ${REPO_ROOT}/vendor" >&2
  exit 1
fi

PYTHON_BIN="${TRANSLATE_PAPER_PYTHON:-}"
if [ -z "${PYTHON_BIN}" ]; then
  for candidate in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "${candidate}")"
      break
    elif [ -x "${candidate}" ]; then
      PYTHON_BIN="${candidate}"
      break
    fi
  done
fi
if [ -z "${PYTHON_BIN}" ]; then
  echo "error: python3.12 is required for vendored macOS PyMuPDF extensions; set TRANSLATE_PAPER_PYTHON" >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}/vendor${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/translatePaper_pycache}"
export TRANSLATE_PDF_WORK_DIR="${TRANSLATE_PDF_WORK_DIR:-/tmp/translatePaper_work}"

exec "${PYTHON_BIN}" "${REPO_ROOT}/translate_pdf_parallel.py" "$@"
