#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf '%s\n' 'Usage: check-radeon-evaluator-isolation.sh WIRE_TEST_BINARY WORK_DIR [legacy|signed-bit|signed-bit-small-channel]' >&2
    exit 2
fi
protocol=${3:-legacy}
case "$protocol" in
    legacy) wire_test=TestEncryptedGenerationAcrossProcesses launches=12 ;;
    signed-bit) wire_test=TestSignedBitReplyAcrossProcesses launches=3 ;;
    signed-bit-small-channel) wire_test=TestSignedBitSmallChannelEnrollmentAcrossProcesses launches=3 ;;
    *) printf 'Unknown wire protocol: %s\n' "$protocol" >&2; exit 2 ;;
esac
binary=$(realpath -e -- "$1")
work=$(realpath -e -- "$2")
script=$(cd -- "$(dirname -- "$0")" && pwd)
run=$(mktemp -d -- "$work/isolation.XXXXXX")
mkdir -- "$run/public" "$run/work"
cp -- "$binary" "$run/public/wire.test"
printf 'client fixture\n' > "$run/client-marker"
printf 'public fixture\n' > "$run/public/read-only-marker"
bash_inside=$(realpath -- "$BASH")
readlink_inside=$(command -v readlink)
if [[ $readlink_inside != /nix/store/* ]]; then
    readlink_inside=$(readlink -- "$readlink_inside")
fi

sandbox="$script/radeon-local-evaluator-sandbox.sh"
client_net_ns=$(readlink /proc/self/ns/net)
export RADEON_WIRE_PRIVATE_MARKER='private test marker'
export GOMAXPROCS=1
unset RADEON_CKKS_MAIN RADEON_SANDBOX_RENDER_NODE

"$bash_inside" "$sandbox" "$run/public" "$run/work" -- "$bash_inside" -c '
    set -eu
    test "$$" -eq 1
    test ! -e "/proc/$1"
    test ! -e "$2"
    test -z "${RADEON_WIRE_PRIVATE_MARKER:-}"
    test "$("$3" /proc/self/ns/net)" != "$4"
    test -r /public/read-only-marker
    if (printf forbidden > /public/read-only-marker) 2>/dev/null; then exit 1; fi
    printf "evaluator scratch\n" > /scratch/proof
    caps=
    nnp=
    while read -r name value _; do
        case "$name" in
            CapBnd:) caps=$value ;;
            NoNewPrivs:) nnp=$value ;;
        esac
    done < /proc/self/status
    test "$caps" = 0000000000000000
    test "$nnp" = 1
    printf "Evaluator PID, environment, filesystem, network namespace and capabilities passed.\n"
' test "$$" "$run/client-marker" "$readlink_inside" "$client_net_ns" > "$run/boundary.log" 2>&1
test "$(< "$run/public/read-only-marker")" = 'public fixture'
test "$(< "$(find "$run/work" -type f -name proof)")" = 'evaluator scratch'

printf 'sandbox=%q\nbash_inside=%q\nreadlink_inside=%q\nclient_net_ns=%q\nlauncher_path=%q\nprotocol=%q\n' \
    "$sandbox" "$bash_inside" "$readlink_inside" "$client_net_ns" "$PATH" "$protocol" > "$run/launcher-config"
printf '#!%s\n' "$bash_inside" > "$run/launcher"
cat >> "$run/launcher" <<'SH'
set -euo pipefail
run=${0%/*}
source "$run/launcher-config"
IFS= read -r client_pid < "$run/client.pid"
export PATH="$launcher_path"
export RADEON_WIRE_PRIVATE_MARKER='private test marker'
case "$protocol" in
    legacy)
        worker=RADEON_TEST_ENCRYPTED_STREAM_WORKER
        mode=${RADEON_TEST_ENCRYPTED_STREAM_WORKER:?}
        case "$mode" in
            complete|failed-exit|extra-reply|short-stream) ;;
            *) exit 2 ;;
        esac
        ;;
    signed-bit)
        worker=RADEON_TEST_SIGNED_BIT_WIRE_WORKER
        mode=${RADEON_TEST_SIGNED_BIT_WIRE_WORKER:?}
        test "$mode" = 1
        ;;
    signed-bit-small-channel)
        worker=RADEON_TEST_SIGNED_BIT_SMALL_CHANNEL_WORKER
        mode=${RADEON_TEST_SIGNED_BIT_SMALL_CHANNEL_WORKER:?}
        test "$mode" = 1
        ;;
esac
exec "$bash_inside" "$sandbox" "$run/public" "$run/work" -- "$bash_inside" -c '
    set -eu
    test ! -e "/proc/$1"
    test ! -e "$2"
    test -z "${RADEON_WIRE_PRIVATE_MARKER:-}"
    test "$("$3" /proc/self/ns/net)" != "$4"
    export GOMAXPROCS=1
    export "$5=$6"
    shift 6
    printf "Isolated CKKS evaluator started.\n" >&2
    exec /public/wire.test "$@"
' evaluator "$client_pid" "$run/client-marker" "$readlink_inside" "$client_net_ns" "$worker" "$mode" "$@"
SH
chmod 700 "$run/launcher"
# The test starts its evaluator via os.Args[0]. Route that child to the launcher.
"$bash_inside" -c '
    printf "%s\n" "$$" > "$1/client.pid"
    exec -a "$1/launcher" "$1/public/wire.test" "-test.run=^$2$" \
        -test.v -test.count=3 -test.parallel=1 -test.timeout=30s
' client "$run" "$wire_test" > "$run/transport.log" 2>&1
test "$(grep -c '^Isolated CKKS evaluator started\.$' "$run/transport.log")" -eq "$launches"
test "$(grep -c "^--- PASS: $wire_test " "$run/transport.log")" -eq 3
printf '%s\n' "$run"
