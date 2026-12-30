#!/bin/sh
# Build a release that runs on other people's machines and pack it.
#
#   scripts/release.sh            writes dist/evolving-minds-VERSION-linux-x86_64.tar.gz
#
# The default build uses every instruction the building machine's
# processor has (.cargo/config.toml). A release is built for x86-64-v3
# instead, which is any Intel or AMD processor since about 2015. The packed
# `em` is then run through `em selfcheck` against both references, so a
# release is only made if it gives the reference bytes.
#
# The archive holds bin/em and bin/em-view, the configs, the Python
# package, the docs, the example brain, the licences of the fonts, and a
# desktop entry with its icon. To install it for one user, from inside the
# unpacked folder:
#
#   install -Dm755 -t ~/.local/bin bin/em bin/em-view
#   install -Dm644 evolving-minds.png ~/.local/share/icons/hicolor/256x256/apps/evolving-minds.png
#   install -Dm644 evolving-minds.desktop ~/.local/share/applications/evolving-minds.desktop
#
# em-view needs em in the same folder as itself.
set -eu
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
name="evolving-minds-$version-linux-x86_64"
target=target-alt/release
# Source paths end up in the binaries, in the messages of a panic. Map the
# build folder and the cargo cache to neutral names, so a release carries
# no path of the machine it was built on.
cargo_home=${CARGO_HOME:-$HOME/.cargo}
RUSTFLAGS="-C target-cpu=x86-64-v3 --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$PWD=/build" \
    cargo build --release --target-dir "$target"
"$target/release/em" selfcheck --against results/determinism/golden.json
"$target/release/em" selfcheck --as sim-2 --against results/determinism/golden-sim-2.json
stage="$target/$name"
rm -rf "$stage"
mkdir -p "$stage/bin"
cp "$target/release/em" "$target/release/em-view" "$stage/bin/"
# Only files git tracks go in, so no cache or local file of the machine it
# was built on can slip into the archive. The determinism references let
# `em selfcheck` run from the unpacked folder. The fonts are built into
# em-view, and their licence texts must go wherever it goes.
git ls-files -z -- configs python docs results/determinism README.md AGENTS.md LICENSE CHANGELOG.md CONTRIBUTING.md \
    'crates/viewer/fonts/OFL-*.txt' crates/viewer/fonts/README.md crates/cli/examples/own_brain.rs \
    | xargs -0 -I{} cp --parents {} "$stage/"
cp dist/evolving-minds.desktop dist/evolving-minds.png "$stage/"
mkdir -p dist
# The files belong to nobody in particular. Without this, tar writes the
# login name of whoever built it beside every file.
tar -C "$target" --owner=0 --group=0 --numeric-owner --sort=name -czf "dist/$name.tar.gz" "$name"
rm -rf "$stage"
echo "dist/$name.tar.gz  $(du -h "dist/$name.tar.gz" | cut -f1)"
