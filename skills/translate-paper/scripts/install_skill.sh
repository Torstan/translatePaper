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
SKILL_DIR="$(cd -P "$(dirname "$SCRIPT_REAL")/.." && pwd)"
SKILL_NAME="$(basename "$SKILL_DIR")"

TARGET="all"
ACTION="install"

while [ $# -gt 0 ]; do
  case "$1" in
    --target)
      [ $# -ge 2 ] || { echo "error: --target requires a value (antigravity|codex|all)" >&2; exit 2; }
      TARGET="$2"
      shift 2
      ;;
    --check)
      ACTION="check"
      shift
      ;;
    --uninstall)
      ACTION="uninstall"
      shift
      ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--target antigravity|codex|all] [--check|--uninstall]"
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "${TARGET}" in
  antigravity) DESTS=("${HOME}/.agents/skills/${SKILL_NAME}") ;;
  codex) DESTS=("${HOME}/.codex/skills/${SKILL_NAME}") ;;
  all) DESTS=("${HOME}/.agents/skills/${SKILL_NAME}" "${HOME}/.codex/skills/${SKILL_NAME}") ;;
  *) echo "error: unsupported --target '${TARGET}' (use antigravity|codex|all)" >&2; exit 2 ;;
esac

install_one() {
  local dest="$1"
  if [ -e "$dest" ] && [ ! -L "$dest" ]; then
    echo "error: refusing to overwrite existing non-symlink path: $dest" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$dest")"
  ln -sfn "$SKILL_DIR" "$dest"
  if [ ! -f "$dest/SKILL.md" ] || [ ! -x "$dest/scripts/translate_paper.sh" ]; then
    echo "error: installed skill missing SKILL.md or executable translate_paper.sh at $dest" >&2
    exit 1
  fi
  echo "installed: $dest -> $SKILL_DIR"
}

check_one() {
  local dest="$1"
  if [ ! -L "$dest" ]; then
    echo "missing or non-symlink: $dest" >&2
    return 1
  fi
  local resolved
  resolved="$(cd -P "$dest" && pwd)"
  if [ "$resolved" != "$SKILL_DIR" ]; then
    echo "mismatch: $dest -> $resolved (expected $SKILL_DIR)" >&2
    return 1
  fi
  if [ ! -f "$dest/SKILL.md" ] || [ ! -x "$dest/scripts/translate_paper.sh" ]; then
    echo "invalid skill contents at $dest" >&2
    return 1
  fi
  echo "ok: $dest -> $resolved"
}

uninstall_one() {
  local dest="$1"
  if [ -L "$dest" ]; then
    rm "$dest"
    echo "removed symlink: $dest"
  elif [ -e "$dest" ]; then
    echo "error: refusing to remove non-symlink path: $dest" >&2
    exit 1
  else
    echo "not installed: $dest"
  fi
}

status=0
for dest in "${DESTS[@]}"; do
  case "$ACTION" in
    install) install_one "$dest" ;;
    check) check_one "$dest" || status=1 ;;
    uninstall) uninstall_one "$dest" ;;
  esac
done
exit "$status"
