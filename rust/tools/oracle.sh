#!/usr/bin/env bash
# oracle.sh [commit]: builds the C++ HiGHS of PORT_BASE (or of the commit given), Release,
# into $HIGHS_ORACLE (default ~/oracle/<commit>), from a detached worktree of this
# repository. Skipped when built. The `highs` binary lands in build/bin.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
base=${1:-$(tr -d '[:space:]' <"$here/PORT_BASE")}
dir=${HIGHS_ORACLE:-$HOME/oracle/$base}
[ -e "$dir/.built" ] && { echo "$dir"; exit 0; }
[ -d "$dir/src" ] || git -C "$here" worktree add --detach "$dir/src" "$base" >&2
cmake -S "$dir/src" -B "$dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DZLIB=ON >/dev/null
cmake --build "$dir/build" -j "${JOBS:-$(nproc)}" >&2
touch "$dir/.built"
echo "$dir"
