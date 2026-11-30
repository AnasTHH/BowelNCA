#!/usr/bin/env bash
# PROPOSED - run only after independent acceptance (issue #20, D18).
# Isolated launcher for the ONE authorized synthetic Stage 1B CPU probe.
#
#   run_octreenca_1b_cpu_probe.sh setup --repo DIR --reviewed-commit SHA [--cert FILE]
#   run_octreenca_1b_cpu_probe.sh run
#   run_octreenca_1b_cpu_probe.sh cleanup
#
# setup (network on): copies the reviewed harness and lock out of a clean
#   BowelNCA checkout at SHA, clones upstream OctreeNCA at the pin, builds a
#   venv from the hash-locked, binary-only lock, then makes all of it
#   root-owned and read-only and creates an unprivileged system user.
# run (network off): starts the harness once, inside
#   - a memory cgroup limited to 4 GiB (swap included or no swap present),
#   - new mount, network and PID namespaces (the network namespace has no
#     interface except a down loopback, so there is no egress),
#   - a 30 minute external timeout (SIGKILL 30 s after SIGTERM),
#   - tmpfs over home, temp, /mnt, /opt, /run and /media so that host
#     credentials and private mounts are not visible,
#   - an unprivileged user with no capabilities, no_new_privs, an empty
#     environment and stdin from /dev/null.
#   It then classifies the termination (exited, timeout, memory-limit,
#   signal) and writes launcher.json next to the harness evidence. An
#   external termination is always FAIL, even when no evidence exists.
#   There is no retry: a second run refuses.
# cleanup: removes the probe root and the probe user.
#
# The run phase refuses if it cannot enforce every bound above. It does not
# and cannot verify that the host is zero-charge; the operator confirms that.
# A pass is plumbing and optimisation evidence only (docs/STAGE_1B_CPU_PROBE.md).
set -euo pipefail
umask 022
export LC_ALL=C

readonly ROOT=/srv/octprobe
readonly PROBE_USER=octprobe
readonly UPSTREAM_URL=https://github.com/MECLabTUDA/OctreeNCA.git
readonly UPSTREAM_COMMIT=0131eeb7282dd07651a59f336deaeddfbb1b53b7
readonly HARNESS=tests/reference/octreenca_1b_cpu_probe.py
readonly LOCK=env/reference/requirements-octreenca-1b.lock
readonly PY=/usr/bin/python3.11
readonly MEM_LIMIT=$((4 * 1024 * 1024 * 1024))
readonly TIME_LIMIT=30m
readonly TIME_LIMIT_S=1800
readonly CGROUP_NAME=octprobe
readonly HIDE_PATHS="/root /home /tmp /var/tmp /mnt /media /opt /run"
cg_ver=""; cg_dir=""   # global: the EXIT trap removes the cgroup

die()  { printf 'REFUSED: %s\n' "$1" >&2; exit 3; }
usage() { sed -n '5,7p' "$0" | sed 's/^# //' >&2; exit 2; }

phase="${1:-}"; [ $# -gt 0 ] && shift
repo=""; reviewed=""; cert=""
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) [ $# -ge 2 ] || usage; repo="$2"; shift 2 ;;
    --reviewed-commit) [ $# -ge 2 ] || usage; reviewed="$2"; shift 2 ;;
    --cert) [ $# -ge 2 ] || usage; cert="$2"; shift 2 ;;
    *) usage ;;
  esac
done
case "$phase" in
  setup)
    [ -n "$repo" ] && [ -n "$reviewed" ] || usage
    [[ "$reviewed" =~ ^[0-9a-f]{40}$ ]] || usage ;;
  run|cleanup)
    [ -z "$repo$reviewed$cert" ] || usage ;;
  *) usage ;;
esac

[ "$(id -u)" -eq 0 ] || die "must run as root in a disposable sandbox (namespaces and cgroups need it)"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "Linux x86_64 required"

no_gpu() {
  local d
  for d in /dev/nvidia* /dev/nvidiactl /dev/kfd /dev/dxg; do
    [ -e "$d" ] && die "a GPU device node is present"
  done
  return 0
}

do_setup() {
  [ ! -e "$ROOT" ] || die "$ROOT already exists (one run only; use cleanup in a new sandbox)"
  [ -x "$PY" ] || die "$PY is missing"
  "$PY" -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' || die "Python 3.11 required"
  [ "$(git -C "$repo" rev-parse HEAD)" = "$reviewed" ] || die "checkout is not at the reviewed commit"
  [ -z "$(git -C "$repo" status --porcelain --untracked-files=all)" ] || die "checkout is not clean"
  no_gpu

  install -d -m 0755 "$ROOT" "$ROOT/bowelnca"
  git -C "$repo" archive --format=tar "$reviewed" "$HARNESS" "$LOCK" | tar -x -C "$ROOT/bowelnca"

  git clone --quiet --no-checkout "$UPSTREAM_URL" "$ROOT/octreenca"
  git -C "$ROOT/octreenca" -c advice.detachedHead=false checkout --quiet --detach "$UPSTREAM_COMMIT"
  [ "$(git -C "$ROOT/octreenca" rev-parse HEAD)" = "$UPSTREAM_COMMIT" ] || die "upstream is not at the pin"

  "$PY" -I -m venv "$ROOT/venv"
  local pip_args=(--isolated --no-cache-dir --disable-pip-version-check --no-input
                  --index-url https://pypi.org/simple)
  [ -z "$cert" ] || pip_args+=(--cert "$cert")
  PIP_CONFIG_FILE=/dev/null "$ROOT/venv/bin/python" -I -m pip install "${pip_args[@]}" \
    --require-hashes --no-deps --only-binary=:all: -r "$ROOT/bowelnca/$LOCK"
  PIP_CONFIG_FILE=/dev/null "$ROOT/venv/bin/python" -I -m pip check --isolated --disable-pip-version-check

  chown -R root:root "$ROOT"
  chmod -R a+rX,go-w "$ROOT"
  id -u "$PROBE_USER" >/dev/null 2>&1 \
    || useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin "$PROBE_USER"
  install -d -m 0700 -o "$PROBE_USER" -g "$PROBE_USER" "$ROOT/out" "$ROOT/out/home" "$ROOT/out/tmp"
  printf '%s\n' "$reviewed" > "$ROOT/setup.ok"
  echo "setup complete; network may now be disabled for the run phase"
}

cgroup_create() {
  # Prints "v1 DIR" or "v2 DIR". Refuses unless the 4 GiB limit reads back.
  local base dir
  # cgroup v1 memory controller
  if [ -d /sys/fs/cgroup/memory ] && [ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
    dir=/sys/fs/cgroup/memory/$CGROUP_NAME
    [ ! -e "$dir" ] || die "cgroup $dir already exists"
    mkdir "$dir"
    echo "$MEM_LIMIT" > "$dir/memory.limit_in_bytes"
    [ "$(cat "$dir/memory.limit_in_bytes")" = "$MEM_LIMIT" ] || die "memory limit did not apply"
    if [ -f "$dir/memory.memsw.limit_in_bytes" ]; then
      echo "$MEM_LIMIT" > "$dir/memory.memsw.limit_in_bytes"
      [ "$(cat "$dir/memory.memsw.limit_in_bytes")" = "$MEM_LIMIT" ] || die "swap limit did not apply"
    elif [ "$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo)" != 0 ]; then
      die "swap is present but the cgroup cannot limit it"
    fi
    echo "v1 $dir"; return
  fi
  base=/sys/fs/cgroup
  if [ -f "$base/cgroup.controllers" ] && grep -qw memory "$base/cgroup.controllers"; then
    dir=$base/$CGROUP_NAME
    [ ! -e "$dir" ] || die "cgroup $dir already exists"
    mkdir "$dir"
    echo "$MEM_LIMIT" > "$dir/memory.max"
    [ "$(cat "$dir/memory.max")" = "$MEM_LIMIT" ] || die "memory limit did not apply"
    if [ -f "$dir/memory.swap.max" ]; then echo 0 > "$dir/memory.swap.max"; fi
    echo "v2 $dir"; return
  fi
  die "no usable memory cgroup; cannot enforce the 4 GiB limit"
}

cgroup_value() {  # cgroup_value VERSION DIR -> "oom_kills max_usage_bytes"
  local oom=0 peak=0
  if [ "$1" = v1 ]; then
    oom="$(awk '$1 == "oom_kill" {print $2}' "$2/memory.oom_control" 2>/dev/null || echo 0)"
    peak="$(cat "$2/memory.max_usage_in_bytes" 2>/dev/null || echo 0)"
  else
    oom="$(awk '$1 == "oom_kill" {print $2}' "$2/memory.events" 2>/dev/null || echo 0)"
    peak="$(cat "$2/memory.peak" 2>/dev/null || echo 0)"
  fi
  echo "${oom:-0} ${peak:-0}"
}

cgroup_remove() {
  local pid
  for pid in $(cat "$1/cgroup.procs" 2>/dev/null); do kill -9 "$pid" 2>/dev/null || true; done
  rmdir "$1" 2>/dev/null || true
}

# Runs as root inside the new mount, network and PID namespaces, then drops
# to the probe user. Arguments: ROOT UID GID REVIEWED_COMMIT HIDE_PATHS.
# shellcheck disable=SC2016  # expanded by the inner shell
readonly INNER='
set -eu
root="$1"; uid="$2"; gid="$3"; commit="$4"; hide="$5"
mount --make-rprivate /
for d in $hide; do
  if [ -d "$d" ]; then mount -t tmpfs -o size=16m,mode=0755,nosuid,nodev tmpfs "$d"; fi
done
mount --bind "$root" "$root"
mount -o remount,bind,ro,nosuid,nodev "$root"
mount --bind "$root/out" "$root/out"
mount -o remount,bind,rw,nosuid,nodev "$root/out"
ifaces="$(awk "NR > 2 {sub(\":\", \"\", \$1); print \$1}" /proc/net/dev | tr "\n" " ")"
[ "$ifaces" = "lo " ] || { echo "REFUSED: network namespace has interfaces: $ifaces" >&2; exit 3; }
cd "$root/out/tmp"   # the old working directory may be under a hidden path
exec setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs \
  --inh-caps=-all --bounding-set=-all \
  env -i PATH=/usr/bin:/bin HOME="$root/out/home" TMPDIR="$root/out/tmp" LC_ALL=C.UTF-8 \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
  "$root/venv/bin/python" -I "$root/bowelnca/tests/reference/octreenca_1b_cpu_probe.py" \
  --upstream "$root/octreenca" --out "$root/out/evidence.json" \
  --diag "$root/out/diag-private.txt" --bowelnca-commit "$commit" </dev/null
'

do_run() {
  [ -f "$ROOT/setup.ok" ] || die "setup has not completed"
  [ ! -e "$ROOT/out/launcher.json" ] && [ ! -e "$ROOT/out/evidence.json" ] \
    || die "the probe already ran (no retry without new authorization)"
  no_gpu
  local reviewed probe_uid probe_gid start end rc oom peak termination outcome evidence=false
  reviewed="$(cat "$ROOT/setup.ok")"
  probe_uid="$(id -u "$PROBE_USER")" && probe_gid="$(id -g "$PROBE_USER")" || die "probe user missing"
  [ "$probe_uid" -ne 0 ] && [ "$probe_gid" -ne 0 ] || die "probe user must not be root"
  read -r cg_ver cg_dir < <(cgroup_create)
  [ -n "${cg_dir:-}" ] || die "cgroup setup failed"
  trap 'cgroup_remove "$cg_dir"' EXIT

  start="$(date +%s)"
  set +e
  # shellcheck disable=SC2016  # $$ and $1 belong to the inner sh
  sh -c 'echo $$ > "$1/cgroup.procs" && shift && exec "$@"' sh "$cg_dir" \
    timeout --kill-after=30s "$TIME_LIMIT" \
    unshare --mount --net --pid --fork --mount-proc \
    bash -c "$INNER" inner "$ROOT" "$probe_uid" "$probe_gid" "$reviewed" "$HIDE_PATHS"
  rc=$?
  set -e
  end="$(date +%s)"
  read -r oom peak < <(cgroup_value "$cg_ver" "$cg_dir")

  if [ "$oom" != 0 ] && [ "$oom" != "" ]; then termination=memory-limit
  elif [ "$rc" -eq 124 ] || { [ "$rc" -eq 137 ] && [ $((end - start)) -ge "$TIME_LIMIT_S" ]; }; then termination=timeout
  elif [ "$rc" -gt 128 ]; then termination=signal
  else termination=exited
  fi
  outcome=FAIL
  if [ -f "$ROOT/out/evidence.json" ]; then
    evidence=true
    if [ "$termination" = exited ]; then
      outcome="$("$PY" -I -c 'import json,sys; o=json.load(open(sys.argv[1]))["outcome"]; print(o if o in ("PASS","PARTIAL","FAIL") else "FAIL")' "$ROOT/out/evidence.json" 2>/dev/null || echo FAIL)"
    fi
  fi
  printf '{\n "launcher": "run_octreenca_1b_cpu_probe.sh",\n "bowelnca_commit": "%s",\n "upstream_commit": "%s",\n "exit_status": %d,\n "termination": "%s",\n "evidence_present": %s,\n "outcome": "%s",\n "wall_seconds": %d,\n "time_limit_seconds": %d,\n "memory_limit_bytes": %d,\n "cgroup": "%s",\n "cgroup_max_usage_bytes": %d,\n "cgroup_oom_kills": %d,\n "network": "empty network namespace (loopback only, down)",\n "retries": 0\n}\n' \
    "$reviewed" "$UPSTREAM_COMMIT" "$rc" "$termination" "$evidence" "$outcome" \
    $((end - start)) "$TIME_LIMIT_S" "$MEM_LIMIT" "$cg_ver" "${peak:-0}" "${oom:-0}" \
    > "$ROOT/out/launcher.json"
  cat "$ROOT/out/launcher.json"
  case "$outcome" in PASS) return 0 ;; PARTIAL) return 1 ;; *) return 2 ;; esac
}

do_cleanup() {
  [ "$ROOT" = /srv/octprobe ] || die "unexpected root"
  rm -rf --one-file-system "$ROOT"
  if id -u "$PROBE_USER" >/dev/null 2>&1; then userdel "$PROBE_USER"; fi
  echo "cleanup complete"
}

case "$phase" in
  setup) do_setup ;;
  run) do_run ;;
  cleanup) do_cleanup ;;
esac
