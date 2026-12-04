#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    printf '%s\n' 'Usage: check-radeon-evaluator-opencl.sh PUBLIC_DIR WORK_DIR OPENCL_VENDOR_DIR' >&2
    exit 2
fi
bundle=$(realpath -e -- "$1")
work=$(realpath -e -- "$2")
vendor=$(realpath -e -- "$3")
script=$(cd -- "$(dirname -- "$0")" && pwd)
bash_inside=$(realpath -- "$BASH")
test -x "$bundle/heartbeat"
export RADEON_SANDBOX_RENDER_NODE=${RADEON_SANDBOX_RENDER_NODE:-/dev/dri/renderD128}

exec bash "$script/radeon-local-evaluator-sandbox.sh" "$bundle" "$work" -- "$bash_inside" -c '
    set -eu
    export RUSTICL_ENABLE=radeonsi OCL_ICD_VENDORS=$1
    coproc PROBE { exec /public/heartbeat "RX 5700 XT"; }
    child=$PROBE_PID
    input=${PROBE[0]}
    cleanup() {
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    }
    trap cleanup EXIT
    if ! IFS= read -r -t 25 tick <&"$input" || [[ $tick != 1 ]]; then
        printf "%s\n" "The isolated probe did not return a valid OpenCL readback." >&2
        exit 1
    fi
    kill -TERM "$child"
    wait "$child"
    trap - EXIT
    printf "%s\n" "Radeon OpenCL readback passed in the evaluator namespace."
' probe "$vendor"
