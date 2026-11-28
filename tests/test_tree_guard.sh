#!/usr/bin/env bash
# Regression test for scripts/check_tree_unchanged.sh (review P1-F03).
# Builds a throwaway Git repository under a temporary directory, never
# touches the real checkout, and removes everything it creates.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
guard="$here/../scripts/check_tree_unchanged.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
fail=0
expect() {  # expect RC DESCRIPTION -- COMMAND...
  local want="$1" what="$2" rc=0; shift 3
  "$@" >/dev/null 2>&1 || rc=$?
  if [ "$rc" -ne "$want" ]; then printf 'FAIL: %s (exit %s, wanted %s)\n' "$what" "$rc" "$want"; fail=1; fi
}

repo="$tmp/repo" snaps="$tmp/snaps"
mkdir -p "$repo/src" "$snaps"
git -C "$repo" init -q
printf '__pycache__/\n*.pyc\n*.npy\ndata/\n' > "$repo/.gitignore"
printf 'x = 1\n' > "$repo/src/mod.py"
git -C "$repo" add -A
git -C "$repo" -c user.name=Fixture -c user.email=fixture@users.noreply.github.com -c core.hooksPath=/dev/null \
  commit -q -m fixture --no-verify
snap="$snaps/before.tsv"

expect 0 'snapshot of a clean tree' -- bash "$guard" snapshot "$snap" "$repo"
expect 0 'unchanged tree passes' -- bash "$guard" compare "$snap" "$repo"
expect 3 'snapshot inside the checked tree is refused' -- bash "$guard" snapshot "$repo/inside.tsv" "$repo"

# Ignored artefacts must be caught although git status does not show them.
mkdir -p "$repo/src/__pycache__"
printf 'bytecode' > "$repo/src/__pycache__/mod.cpython-38.pyc"
[ -z "$(git -C "$repo" status --porcelain --untracked-files=all --ignored=no)" ] \
  || { printf 'FAIL: fixture is not actually ignored by git\n'; fail=1; }
expect 1 'ignored bytecode file is detected' -- bash "$guard" compare "$snap" "$repo"
rm -rf "$repo/src/__pycache__"
expect 0 'tree passes again after the ignored file is removed' -- bash "$guard" compare "$snap" "$repo"

mkdir -p "$repo/data"; printf 'x' > "$repo/data/volume.npy"
expect 1 'ignored data directory is detected' -- bash "$guard" compare "$snap" "$repo"
rm -rf "$repo/data"

printf 'x = 2\n' > "$repo/src/mod.py"
expect 1 'modified tracked file is detected' -- bash "$guard" compare "$snap" "$repo"
printf 'x = 1\n' > "$repo/src/mod.py"

chmod 755 "$repo/src/mod.py"
expect 1 'permission change is detected' -- bash "$guard" compare "$snap" "$repo"
chmod 644 "$repo/src/mod.py"

rm "$repo/src/mod.py"
expect 1 'deleted file is detected' -- bash "$guard" compare "$snap" "$repo"
printf 'x = 1\n' > "$repo/src/mod.py"
chmod 644 "$repo/src/mod.py"
expect 0 'restored tree passes' -- bash "$guard" compare "$snap" "$repo"

# Changes inside .git are out of scope (Git's own bookkeeping).
git -C "$repo" config fixture.marker 1
expect 0 '.git internals are excluded' -- bash "$guard" compare "$snap" "$repo"

# Unusual names are withheld, not printed.
printf 'x' > "$repo/src/odd name.pyc"
out="$(bash "$guard" compare "$snap" "$repo" 2>&1 || true)"
grep -q 'path withheld' <<<"$out" || { printf 'FAIL: unusual path not withheld\n'; fail=1; }
rm -f "$repo/src/odd name.pyc"

if [ "$fail" -ne 0 ]; then exit 1; fi
printf 'PASS: tree guard detects ignored, modified, deleted and permission changes\n'
