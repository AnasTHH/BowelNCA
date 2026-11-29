#!/usr/bin/env bash
# Detect any filesystem change inside a checkout, including Git-ignored
# files (bytecode, caches, data or binary outputs), between two points in
# time. Used by CI around the synthetic test suite (review P1-F03).
#
#   scripts/check_tree_unchanged.sh snapshot SNAPSHOT_FILE [ROOT]
#   scripts/check_tree_unchanged.sh compare  SNAPSHOT_FILE [ROOT]
#
# The inventory lists every entry under ROOT (default: the repository top
# level) except the .git directory: entry type, permission bits, size and
# SHA-256 of regular files, and symlink targets. Nothing is followed. The
# snapshot file must live OUTSIDE ROOT so the check does not see itself.
# Paths and symlink targets are hex-encoded byte for byte (od -v: no
# suppression of repeated blocks), so every record is unambiguous whatever
# characters a name contains (review P1-F03a).
#
# Scope: this is a before/after inventory comparison. It is not a security
# sandbox, and it cannot see transient writes that are undone before the
# comparison, or changes outside ROOT. It complements, and does not
# replace, the repository policy and publication checks.
#
# Exit status: 0 unchanged (compare) or snapshot written, 1 changes found,
# 2 usage error, 3 internal error. Output names changed paths only when
# they use plain characters; file contents are never printed.
set -euo pipefail

die() { printf 'ERROR: %s\n' "$1" >&2; exit 3; }
usage() { printf 'usage: %s snapshot|compare SNAPSHOT_FILE [ROOT]\n' "$0" >&2; exit 2; }

[ "$#" -ge 2 ] && [ "$#" -le 3 ] || usage
mode="$1" snap="$2"
case "$mode" in snapshot|compare) ;; *) usage ;; esac
root="${3:-$(git rev-parse --show-toplevel 2>/dev/null)}" || die 'not inside a Git repository and no ROOT given'
[ -d "$root" ] || die 'ROOT is not a directory'
root="$(cd "$root" && pwd -P)" || die 'cannot resolve ROOT'

snap_dir="$(cd "$(dirname "$snap")" 2>/dev/null && pwd -P)" || die 'snapshot directory does not exist'
case "$snap_dir/" in "$root"/*) die 'snapshot file must be outside the checked directory' ;; esac
snap="$snap_dir/$(basename "$snap")"

# hex_bytes: lossless lowercase hex of stdin, one line, no separators.
hex_bytes() { od -An -v -tx1 | tr -d ' \n'; }

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum -- "$1" | cut -d' ' -f1
  else shasum -a 256 -- "$1" | cut -d' ' -f1; fi
}

inventory() {
  local path rel full kind mode size extra
  (cd "$root" && find . -path ./.git -prune -o -print0) | LC_ALL=C sort -z | while IFS= read -r -d '' path; do
    [ "$path" = . ] && continue
    rel="${path#./}"
    full="$root/$rel"
    if [ -L "$full" ]; then
      # readlink appends exactly one newline; encoding it keeps the
      # target's own trailing newlines distinguishable.
      kind=l; extra="$(readlink -- "$full" | hex_bytes)" || die 'readlink failed'
    elif [ -d "$full" ]; then
      kind=d; extra=-
    elif [ -f "$full" ]; then
      kind=f; extra="$(hash_file "$full")" || die 'hashing failed'
    else
      kind=o; extra=-
    fi
    mode="$(stat -c %a -- "$full" 2>/dev/null || stat -f %Lp -- "$full")" || die 'stat failed'
    size="$(stat -c %s -- "$full" 2>/dev/null || stat -f %z -- "$full")" || die 'stat failed'
    # Encode the path so names with newlines or tabs stay on one record.
    printf '%s\t%s\t%s\t%s\t%s\n' "$(printf '%s' "$rel" | hex_bytes)" "$kind" "$mode" "$size" "$extra"
  done
}

if [ "$mode" = snapshot ]; then
  inventory > "$snap" || die 'inventory failed'
  printf 'snapshot: %s entries recorded (excluding .git)\n' "$(wc -l < "$snap" | tr -d ' ')"
  exit 0
fi

[ -f "$snap" ] || die 'snapshot file not found'
now="$(mktemp)" || die 'mktemp failed'
trap 'rm -f "$now"' EXIT
inventory > "$now" || die 'inventory failed'
if cmp -s "$snap" "$now"; then
  printf 'PASS: no file or directory under the checkout was created, changed or removed\n'
  exit 0
fi

printf 'FAIL: the checkout changed (ignored files included):\n'
decode() { printf '%b' "$(printf '%s' "$1" | sed 's/../\\x&/g')"; }
# Paths whose record is new, removed or different.
changed="$(LC_ALL=C comm -3 <(LC_ALL=C sort "$snap") <(LC_ALL=C sort "$now") | sed 's/^\t//' | cut -f1 | LC_ALL=C sort -u)"
while IFS= read -r enc; do
  [ -n "$enc" ] || continue
  p="$(decode "$enc")"
  if [[ "$p" =~ ^[A-Za-z0-9._/-]+$ ]]; then printf '  %s\n' "$p"; else printf '  <path withheld>\n'; fi
done <<<"$changed"
exit 1
