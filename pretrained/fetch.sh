#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

source_revision=e9a0662938b5fdc73299bd0eae9b513c385ab3e9
checkpoint=https://huggingface.co/xelananv/fhe-ssm-pbd430a/resolve/1ebf0ef3259fdd570c6e582b03dc2e64e1891c2c
tokenizer=https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/c292233c833e336628618a88a648727eb3dff0a7/tokenizer.json
corpus=https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt
mkdir -p inputs vendor ../radeon

if [[ ! -e vendor/fhe-ssm/.git ]]; then
    git init -q vendor/fhe-ssm
    git -C vendor/fhe-ssm remote add origin https://github.com/xelananv/fhe-ssm.git
fi
if [[ $(git -C vendor/fhe-ssm rev-parse --verify HEAD 2>/dev/null || true) != "$source_revision" ]]; then
    git -C vendor/fhe-ssm fetch --depth=1 origin "$source_revision"
    git -C vendor/fhe-ssm checkout --detach FETCH_HEAD
fi

verify() {
    printf '%s  %s\n' "$2" "$1" | sha256sum --check --status
}

fetch() {
    local url=$1 path=$2 digest=$3
    if [[ -f $path ]] && verify "$path" "$digest"; then
        return
    fi
    curl --fail --location --retry 2 --silent --show-error --output "$path.part" "$url?download=true"
    verify "$path.part" "$digest" || { printf 'Digest mismatch for %s\n' "$path" >&2; return 1; }
    mv -- "$path.part" "$path"
}

fetch "$checkpoint/pbd430a_config.json" inputs/pbd430a_config.json \
    1829d34eeddbbfc4ce023a43d828085c6e71a2a941e7da8aa17790544b770ba7
fetch "$checkpoint/pbd430a_weights.npz" inputs/pbd430a_weights.npz \
    3ec3f1d8b9b71e7eee38055a7621213991c6417a89576f1c02590963293e784b
fetch "$tokenizer" inputs/tokenizer.json \
    c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624
fetch "$corpus" ../radeon/tinyshakespeare.txt \
    86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
