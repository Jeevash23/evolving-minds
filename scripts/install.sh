#!/bin/sh
# Copy em and em-view out of the build folder, so that a launcher or an MCP
# client that points at them still works when target/ is cleaned or rebuilt.
#
#   scripts/install.sh            into ~/.local/opt/evolving-minds
#   scripts/install.sh FOLDER     into FOLDER
#
# Run it after each `cargo build --release`. The two programs are kept side
# by side, because the app starts em from its own folder. Nothing else is
# changed. A program that is running keeps the copy it was started from.
set -eu
to=${1:-$HOME/.local/opt/evolving-minds}
root=$(cd "$(dirname "$0")/.." && pwd)
from=${CARGO_TARGET_DIR:-$root/target}/release
for p in em em-view; do
    if [ ! -x "$from/$p" ]; then
        echo "error: $from/$p is not there. Run: cargo build --release" >&2
        exit 1
    fi
done
mkdir -p "$to"
# Both are copied under other names first and then renamed, so a full disk
# or an interruption leaves the old pair in place.
for p in em em-view; do
    install -m755 "$from/$p" "$to/.$p.new"
done
for p in em em-view; do
    mv -f "$to/.$p.new" "$to/$p"
done
echo "$to: $("$to/em" --version)"
