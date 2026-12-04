#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    printf '%s\n' 'Usage: check-radeon-evaluator-isolation.sh WIRE_TEST_BINARY WORK_DIR' >&2
    exit 2
fi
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

export RADEON_WIRE_FIXTURE_DIRECTORY="$run"
export RADEON_WIRE_SANDBOX="$script/radeon-local-evaluator-sandbox.sh"
export RADEON_WIRE_PRIVATE_MARKER='private test marker'
export GOMAXPROCS=1
unset RADEON_CKKS_MAIN RADEON_SANDBOX_RENDER_NODE

bash "$RADEON_WIRE_SANDBOX" "$run/public" "$run/work" -- "$bash_inside" -c '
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
' test "$$" "$run/client-marker" "$readlink_inside" "$(readlink /proc/self/ns/net)" > "$run/boundary.log" 2>&1
test "$(< "$run/public/read-only-marker")" = 'public fixture'
test "$(< "$(find "$run/work" -type f -name proof)")" = 'evaluator scratch'

cat > "$run/launcher" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
run=${RADEON_WIRE_FIXTURE_DIRECTORY:?}
mode=${RADEON_TEST_ENCRYPTED_STREAM_WORKER:?}
case "$mode" in
    complete|failed-exit|extra-reply|short-stream) ;;
    *) exit 2 ;;
esac
exec bash "$RADEON_WIRE_SANDBOX" "$run/public" "$run/work" -- "$(realpath -- "$BASH")" -c '
    set -eu
    test ! -e "/proc/$1"
    test ! -e "$2"
    test -z "${RADEON_WIRE_PRIVATE_MARKER:-}"
    export GOMAXPROCS=1
    export RADEON_TEST_ENCRYPTED_STREAM_WORKER=$3
    shift 3
    printf "Isolated CKKS evaluator started.\n" >&2
    exec /public/wire.test "$@"
' evaluator "$RADEON_WIRE_CLIENT_PID" "$run/client-marker" "$mode" "$@"
SH
chmod 700 "$run/launcher"
# The test starts its evaluator via os.Args[0]. Route that child to the launcher.
bash -c '
    export RADEON_WIRE_CLIENT_PID=$$
    exec -a "$1" "$2" -test.run="^TestEncryptedGenerationAcrossProcesses$" \
        -test.v -test.count=3 -test.parallel=1 -test.timeout=15s
' client "$run/launcher" "$run/public/wire.test" > "$run/transport.log" 2>&1
test "$(grep -c '^Isolated CKKS evaluator started\.$' "$run/transport.log")" -eq 12
test "$(grep -c '^--- PASS: TestEncryptedGenerationAcrossProcesses ' "$run/transport.log")" -eq 3
printf '%s\n' "$run"
