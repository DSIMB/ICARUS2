#!/bin/sh
# Packs a binary as a release does: FOLDER/icarus-TARGET.tar.gz, whose one folder is icarus-VERSION-TARGET. The name
# of the archive holds no version, so that install.sh finds the latest release under a fixed address.
#
#   scripts/package.sh BINARY TARGET FOLDER
set -eu

repo=$(cd "$(dirname "$0")/.." && pwd)
binary=$1 target=$2
mkdir -p "$3"
out=$(cd "$3" && pwd)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/Cargo.toml" | head -n 1)
name=icarus-$version-$target
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/$name"
cp "$binary" "$work/$name/icarus"
chmod 755 "$work/$name/icarus"
cp "$repo/CHANGELOG.md" "$repo/LICENSE" "$repo/THIRD_PARTY_NOTICES.md" "$repo/docs/OUTPUT.md" "$work/$name/"
cat > "$work/$name/README.txt" << END
ICARUS2 $version ($target)

Put the file icarus in a folder of your PATH, then try: icarus align 4AKE 1AKE
Documentation: https://github.com/DSIMB/ICARUS2/wiki (OUTPUT.md describes every column and file)
END
# (made by `cargo about` in a release: the licences of the Rust crates inside the binary)
if [ -e "$repo/THIRD_PARTY_LICENSES.html" ]; then cp "$repo/THIRD_PARTY_LICENSES.html" "$work/$name/"; fi
case $target in *-gpu) cp "$repo/vendor/cuda-oxide/LICENSE" "$work/$name/LICENSE-cuda-oxide" ;; esac

# the same files give the same archive: names in order, the date of the commit, no owner
date=$(git -C "$repo" log -1 --format=%ct 2> /dev/null) || date=$(date +%s)
if tar --version 2> /dev/null | grep -q GNU; then
    tar -C "$work" --sort=name --mtime="@$date" --owner=0 --group=0 --numeric-owner -cf "$work/a.tar" "$name"
else
    find "$work/$name" -exec touch -h -t "$(date -r "$date" +%Y%m%d%H%M.%S)" {} +
    tar -C "$work" --uid 0 --gid 0 --numeric-owner -cf "$work/a.tar" "$name"
fi
gzip -9n < "$work/a.tar" > "$out/icarus-$target.tar.gz"
echo "$out/icarus-$target.tar.gz"
