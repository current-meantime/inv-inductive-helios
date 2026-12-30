#!/bin/bash
# Original server only. Copy an exact allowlist with private permissions.
# No rsync --delete, credential copying, recursive project transfer or agent forwarding.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src=/mnt/local/projects/karmelam/inv-inductive
host="${M12_HOST:?set approved SSH destination}"
data="${M12_DATA:?set absolute scratch path ending in /inv-inductive}"
repo="${M12_REPO:?set absolute Helios checkout ending in /inv-inductive}"
[[ "$host" =~ ^[a-zA-Z0-9._@-]+$ && "$host" != -* && "$data" =~ ^/[a-zA-Z0-9._/-]+/inv-inductive$ && "$repo" =~ ^/[a-zA-Z0-9._/-]+/plgguseby/plgkaem/inv-inductive$ && "$data" != "$repo" ]] || { echo 'Invalid SSH destination' >&2; exit 1; }
args=(-ptL --partial-dir=.partial --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= --info=progress2)
case "${1:?bootstrap, prestage, A, B, return-A or return-B}" in
bootstrap|prestage|A|B)
    # Use -L for pinned model files. Do not copy group ownership or world permissions.
    rsync "${args[@]}" --files-from="private/$1.files" "$src/" "$host:$data/"
    if [[ "$1" != prestage ]]; then
        rsync "${args[@]}" "private/$1.json" "$host:$repo/private/"
    fi ;;
return-A|return-B)
    wave="${1#return-}"
    mkdir -p "private/$wave/return"
    rsync -rt --partial-dir=.partial --include='/*.zip' --include='/index.json' --include='/post.json' --exclude='*' "$host:$data/$wave/return/" "private/$wave/return/" ;;
*) echo 'Unknown operation' >&2; exit 2 ;;
esac
