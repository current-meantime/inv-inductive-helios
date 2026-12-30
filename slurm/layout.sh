#!/bin/bash
# Run once from the clone on a login node. Leave all heavy paths on private scratch.
set -euo pipefail
umask 077
test "$PWD" = "${PLG_GROUPS_STORAGE:?}/plgguseby/plgkaem/inv-inductive" || { echo 'Unexpected project path' >&2; exit 1; }
dest="${SCRATCH:?}/inv-inductive"
mkdir -p private "$dest"/{work,models,tracking,inputs,M12,A,B}
for p in work models tracking inputs M12/lock.json private/A private/B; do
    target="$dest/${p#private/}"
    if [[ -L "$p" && $(readlink "$p") == "$target" ]]; then continue; fi
    ln -sT "$target" "$p"
done
printf 'Private rsync root %s\n' "$dest"
