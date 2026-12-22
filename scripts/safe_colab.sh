#!/usr/bin/env bash
# scripts/safe_colab.sh -- Hard-timeout, single-session Google Colab runner (zero-zombie guarantee)
#
# Usage:
#   bash scripts/safe_colab.sh <session_name> <kind:cpu|gpu-t4|gpu-l4> <bundle.tar.gz> <runner.py> <remote_result> <local_result> [exec_timeout_sec]
#
# Guarantees:
#   - Every colab CLI call (new / upload / exec / download / stop) runs under `timeout -k 5`.
#   - Trap on EXIT / INT / TERM stops ONLY `-s "$SESSION"` (NEVER `colab stop --all`).
#   - Refuses empty session names or `--all`.
set -euo pipefail

if [ "$#" -lt 6 ]; then
    echo "Usage: $0 <session> <cpu|gpu-t4|gpu-l4> <bundle.tar.gz> <runner.py> <remote_result> <local_result> [exec_timeout_sec]" >&2
    exit 2
fi

SESSION="$1"
KIND="$2"
BUNDLE="$3"
RUNNER="$4"
REMOTE_RESULT="$5"
LOCAL_RESULT="$6"
EXEC_TIMEOUT="${7:-360}"
# COLAB_BIN: explicit colab CLI path; otherwise `colab` on PATH, then ~/.local/bin/colab.
COLAB="${COLAB_BIN:-$(command -v colab 2>/dev/null || echo "$HOME/.local/bin/colab")}"

if [ -z "$SESSION" ] || [ "$SESSION" = "--all" ] || [[ "$SESSION" == -* ]]; then
    echo "[safe_colab] Refusing unsafe session name: '$SESSION'" >&2
    exit 2
fi

cleanup() {
    echo "=== [safe_colab] STOPPING SESSION '$SESSION' ONLY ==="
    timeout --signal=TERM --kill-after=5 25 "$COLAB" stop -s "$SESSION" || true
    echo "=== [safe_colab] POST-CLEANUP colab ls ==="
    timeout --signal=TERM --kill-after=5 15 "$COLAB" ls 2>&1 || true
}
trap cleanup EXIT INT TERM

TMP_RUNNER=$(mktemp /tmp/safe_colab_runner_XXXXXX.py)
tr -d '\r' < "$RUNNER" > "$TMP_RUNNER"
trap 'rm -f "$TMP_RUNNER"; cleanup' EXIT INT TERM

echo "=== [safe_colab] CREATING SESSION '$SESSION' ($KIND) ==="
case "$KIND" in
    cpu)
        timeout --signal=TERM --kill-after=5 90 "$COLAB" new -s "$SESSION" --high-mem
        ;;
    gpu-t4)
        if ! timeout --signal=TERM --kill-after=5 90 "$COLAB" new -s "$SESSION" --gpu T4; then
            echo "[safe_colab] T4 unavailable, trying L4..."
            timeout --signal=TERM --kill-after=5 90 "$COLAB" new -s "$SESSION" --gpu L4
        fi
        ;;
    gpu-l4)
        timeout --signal=TERM --kill-after=5 90 "$COLAB" new -s "$SESSION" --gpu L4
        ;;
    *)
        echo "[safe_colab] Unknown kind '$KIND' (expected cpu | gpu-t4 | gpu-l4)" >&2
        exit 2
        ;;
esac

echo "=== [safe_colab] UPLOADING $BUNDLE ==="
timeout --signal=TERM --kill-after=5 60 "$COLAB" upload -s "$SESSION" "$BUNDLE" "/tmp/$(basename "$BUNDLE")"

echo "=== [safe_colab] EXECUTING (timeout ${EXEC_TIMEOUT}s) ==="
timeout --signal=TERM --kill-after=5 $((EXEC_TIMEOUT + 30)) "$COLAB" exec -s "$SESSION" --timeout "$EXEC_TIMEOUT" -f "$TMP_RUNNER"

echo "=== [safe_colab] DOWNLOADING $REMOTE_RESULT -> $LOCAL_RESULT ==="
timeout --signal=TERM --kill-after=5 60 "$COLAB" download -s "$SESSION" "$REMOTE_RESULT" "$LOCAL_RESULT"
echo "=== [safe_colab] DONE ==="
