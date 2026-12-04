#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || ! $1 =~ ^[1-9][0-9]*$ || $2 != /* || $5 != -- ]]; then
    printf '%s\n' 'Usage: radeon-isolated-worker.sh CLIENT_PID CLIENT_MARKER CLIENT_NET_NS READLINK -- EVALUATOR [ARGS]' >&2
    exit 2
fi
client_pid=$1
client_marker=$2
client_net_ns=$3
readlink_tool=$4
shift 5

test "$$" -eq 1
read -r inner_uid outer_uid _ < /proc/self/uid_map
[[ $inner_uid == 0 && $outer_uid != 0 && $EUID == 0 ]]
test ! -e "/proc/$client_pid"
test ! -e "$client_marker"
test -z "${RADEON_TEST_CLIENT_ONLY+x}"
[[ $("$readlink_tool" /proc/self/ns/net) != "$client_net_ns" ]]

caps=
nnp=
while read -r name value _; do
    case "$name" in
        CapBnd:) caps=$value ;;
        NoNewPrivs:) nnp=$value ;;
    esac
done < /proc/self/status
[[ $caps == 0000000000000000 && $nnp == 1 ]]

test -r /public/read-only-marker
if (printf forbidden > /public/read-only-marker) 2>/dev/null; then
    printf '%s\n' 'Evaluator public bundle is writable.' >&2
    exit 1
fi
nodes=(/dev/dri/*)
[[ ${#nodes[@]} == 1 && -c ${nodes[0]} && ${nodes[0]} == /dev/dri/renderD* ]]
printf '%s\n' verified > /scratch/isolation-proof
printf '%s\n' 'Radeon evaluator isolation verified: pid user network environment mounts capabilities render-node' >&2
exec "$@"
