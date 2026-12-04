#!/usr/bin/env bash
set -euo pipefail

nix_tool() {
    local path
    path=$(command -v "$1")
    if [[ $path != /nix/store/* ]]; then
        path=$(readlink -- "$path")
    fi
    if [[ $path != /nix/store/* || ! -x $path ]]; then
        printf 'The evaluator launcher needs a Nix store path for %s.\n' "$1" >&2
        return 1
    fi
    printf '%s\n' "$path"
}

if [[ ${1:-} == --inside ]]; then
    shift
    public=$1
    scratch=$2
    new_root=$3
    render=$4
    setpriv_bin=$5
    env_bin=$6
    shift 6
    read -r inner_uid outer_uid _ < /proc/self/uid_map
    if [[ $EUID != 0 || $inner_uid != 0 || $outer_uid == 0 ]]; then
        printf '%s\n' 'The inner launcher requires a mapped unprivileged user namespace.' >&2
        exit 1
    fi

    expose_read_only() {
        mount --bind "$1" "$2"
        mount -o remount,bind,ro,nosuid,nodev "$2"
    }

    mount -t tmpfs -o mode=0755,nosuid,nodev tmpfs "$new_root"
    mkdir -p "$new_root"/{nix/store,public,scratch,tmp,dev,proc,old-root}
    chmod 1777 "$new_root/tmp"
    expose_read_only /nix/store "$new_root/nix/store"
    expose_read_only "$public" "$new_root/public"
    mount --bind "$scratch" "$new_root/scratch"
    mount -o remount,bind,nosuid,nodev,noexec "$new_root/scratch"
    mount -t proc -o nosuid,nodev,noexec proc "$new_root/proc"
    for path in /dev/null /dev/urandom; do
        touch "$new_root$path"
        mount --bind "$path" "$new_root$path"
    done
    if [[ $render != - ]]; then
        mkdir -p "$new_root"/{dev/dri,sys/dev/char,sys/devices}
        expose_read_only /sys/dev/char "$new_root/sys/dev/char"
        expose_read_only /sys/devices "$new_root/sys/devices"
        node="/dev/dri/${render##*/}"
        touch "$new_root$node"
        mount --bind "$render" "$new_root$node"
    fi
    unmount_bin=$(realpath -- /run/current-system/sw/bin/umount)
    rmdir_bin=$(nix_tool rmdir)
    cd "$new_root"
    pivot_root . old-root
    cd /
    "$unmount_bin" -l /old-root
    "$rmdir_bin" /old-root
    exec "$setpriv_bin" --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs \
        "$env_bin" -i HOME=/scratch TMPDIR=/tmp LANG=C PATH= "$@"
fi

if [[ $# -lt 4 || $3 != -- ]]; then
    printf '%s\n' 'Usage: radeon-local-evaluator-sandbox.sh PUBLIC_DIR WORK_DIR -- /public/EVALUATOR [ARGS]' >&2
    exit 2
fi
public=$(realpath -e -- "$1")
work=$(realpath -e -- "$2")
shift 3
if [[ $EUID == 0 || ! -d $public || ! -d $work || $public == / || $work == / ]]; then
    printf '%s\n' 'Run as an ordinary user with explicit public and work directories.' >&2
    exit 2
fi
case "$work/" in
    "$public/"*)
        printf '%s\n' 'Keep writable scratch outside the public directory.' >&2
        exit 2
        ;;
esac
render=${RADEON_SANDBOX_RENDER_NODE:--}
if [[ $render != - ]]; then
    if [[ ! $render =~ ^/dev/dri/renderD[0-9]+$ || ! -c $render ]]; then
        printf '%s\n' 'Set RADEON_SANDBOX_RENDER_NODE to a DRM render device.' >&2
        exit 2
    fi
fi
setpriv_bin=$(nix_tool setpriv)
env_bin=$(nix_tool env)
session=$(mktemp -d -- "$work/evaluator.XXXXXX")
mkdir -- "$session/root" "$session/scratch"
exec unshare --user --map-root-user --mount --pid --fork --kill-child --net --propagation private \
    "$BASH" --noprofile --norc "$(realpath -- "$0")" --inside \
    "$public" "$session/scratch" "$session/root" "$render" "$setpriv_bin" "$env_bin" "$@"
