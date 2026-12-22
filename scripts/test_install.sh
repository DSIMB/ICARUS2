#!/bin/sh
# Tests install.sh without publishing anything: FOLDER holds the files of a release (icarus-TARGET.tar.gz and
# SHA256SUMS) for this processor.
#
#   scripts/test_install.sh FOLDER              in Linux distributions, with Docker
#   scripts/test_install.sh FOLDER --here       on this machine, in a temporary home (macOS)
set -eu

release=$(cd "$1" && pwd)
repo=$(cd "$(dirname "$0")/.." && pwd)
arch=$(uname -m)
[ "$arch" != arm64 ] || arch=aarch64

# What is run on each machine: the installation, then an alignment whose scores are known.
# shellcheck disable=SC2016 # (expanded there, not here)
try='
set -e
log=$(mktemp)
ICARUS_FROM=$RELEASE sh $REPO/install.sh 2> "$log" || { cat "$log"; exit 1; }
PATH=$HOME/.local/bin:$PATH
got=$(icarus align $REPO/tests/data/d1nls__.pdb $REPO/tests/data/d2bqpa_.pdb --tsv -q | cut -f 1-20)
[ "$got" = "$(cat $REPO/tests/data/golden/align.tsv)" ] || { echo "other scores than expected: $got"; exit 1; }
sed -n "s/^  build *//p" "$log"
'

if [ "${2:-}" = --here ]; then
    home=$(mktemp -d)
    HOME=$home RELEASE=$release REPO=$repo SHELL=/bin/zsh sh -c "$try"
    grep -q '.local/bin' "$home/.zshrc"
    rm -rf "$home"
    echo "installed on this machine"
    exit 0
fi

run() { docker run --rm -e RELEASE=/release -e REPO=/repo -v "$release":/release:ro -v "$repo":/repo:ro "$@"; }

# expect IMAGE BUILD: installs in this distribution, as root, and checks which build was taken
expect() {
    got=$(run "$1" sh -c "$try") || { echo "FAILED in $1: $got"; exit 1; }
    [ "$got" = "$2" ] || { echo "FAILED: $1 took '$got', expected '$2'"; exit 1; }
    echo "ok  $1: $got"
}
expect ubuntu:26.04 "$arch-unknown-linux-gnu"
expect ubuntu:22.04 "$arch-unknown-linux-gnu"
expect debian:12-slim "$arch-unknown-linux-gnu"
expect fedora:latest "$arch-unknown-linux-gnu"
expect almalinux:8 "$arch-unknown-linux-gnu" # glibc 2.28, the oldest for the glibc builds
expect alpine:latest "$arch-unknown-linux-musl" # no glibc
expect centos:7 "$arch-unknown-linux-musl" # glibc 2.17

# As an ordinary user: without SHELL (Docker, cron), twice, with other shells and in another folder.
# shellcheck disable=SC2016 # (expanded in the container)
run -u ubuntu ubuntu:24.04 bash -c '
set -eu
trap "echo \"FAILED at line \$LINENO of the user test\"; cat log" ERR
export ICARUS_FROM=$RELEASE
cd "$HOME"
install() { sh "$REPO/install.sh" "$@" 2> log; }
unset SHELL; install
grep -q "added to your PATH in $HOME/.profile" log
export SHELL=/bin/bash; install; install
[ "$(grep -c "^export PATH=" .bashrc)" = 1 ]
env -u ICARUS_FROM bash -ic "icarus --version" 2> /dev/null | grep -q "^icarus "
SHELL=/usr/bin/fish install
grep -q "^fish_add_path" .config/fish/conf.d/icarus.fish
SHELL=/bin/zsh install --no-modify-path
[ ! -e .zshrc ]
SHELL=/bin/zsh install --dir "my tools"
grep -qF "export PATH=\"$HOME/my tools:" .zshrc
"$HOME/my tools/icarus" --version > /dev/null
if install --dir "a\$b"; then echo "FAILED: a folder name with a dollar was accepted"; exit 1; fi
if install --version 2.21.0; then echo "FAILED: a version was accepted with ICARUS_FROM"; exit 1; fi
install --dir "~/quoted"
"$HOME/quoted/icarus" --version > /dev/null
' || exit 1
echo "ok  an ordinary user, with bash, zsh, fish and no shell"

# Over the network, with curl and with the wget of Alpine
port=8377
python3 -m http.server $port --bind 127.0.0.1 --directory "$release" > /dev/null 2>&1 &
server=$!
trap 'kill $server' EXIT
tries=0
until python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$port/SHA256SUMS')" 2> /dev/null; do
    tries=$((tries + 1))
    [ $tries -lt 50 ] || { echo "FAILED: no local server"; exit 1; }
    sleep 0.2
done
for image in almalinux:8 alpine:latest; do
    docker run --rm --network host -e ICARUS_FROM=http://127.0.0.1:$port -v "$repo":/repo:ro $image \
        sh -c 'sh /repo/install.sh && icarus --version' > /dev/null 2>&1 || { echo "FAILED: download in $image"; exit 1; }
    echo "ok  download in $image"
done

# Without tar, the script says what is missing.
# shellcheck disable=SC2016 # (expanded in the container)
if said=$(run ubuntu:22.04 sh -c 'rm -f "$(command -v tar)"; ICARUS_FROM=$RELEASE sh $REPO/install.sh 2>&1'); then
    echo "FAILED: installed without tar: $said"
    exit 1
fi
case $said in *'needs tar'*) echo "ok  a machine without tar is told so" ;; *) echo "FAILED: $said"; exit 1 ;; esac

# Which build is chosen next to an NVIDIA GPU: a stand-in for nvidia-smi answers for the driver.
# gpu DRIVER COMPUTE IMAGE BUILD
gpu() {
    # shellcheck disable=SC2016 # (expanded in the container)
    got=$(run -e FAKE="NVIDIA Test, $1, $2" "$3" sh -c '
        printf "#!/bin/sh\necho \"\$FAKE\"\n" > /usr/bin/nvidia-smi
        chmod 755 /usr/bin/nvidia-smi
        ICARUS_FROM=$RELEASE sh $REPO/install.sh --dry-run 2>&1 | sed -n "s/^  build *//p"')
    [ "$got" = "$4" ] || { echo "FAILED: driver $1, compute capability $2 on $3: '$got', expected '$4'"; exit 1; }
    echo "ok  driver $1, compute capability $2 on $3: $got"
}
gpu 595.99.02 8.6 ubuntu:22.04 "$arch-unknown-linux-gnu-gpu"
gpu 580.65.06 7.5 ubuntu:22.04 "$arch-unknown-linux-gnu-gpu"
gpu 570.10 8.6 ubuntu:22.04 "$arch-unknown-linux-gnu"  # driver too old
gpu 595.99.02 6.1 ubuntu:22.04 "$arch-unknown-linux-gnu" # GPU too old
gpu 595.99.02 8.6 alpine:latest "$arch-unknown-linux-musl" # no glibc
gpu 595.99.02 12.0 centos:7 "$arch-unknown-linux-musl" # glibc too old
gpu 595.99.02 12.0 almalinux:8 "$arch-unknown-linux-gnu-gpu"
gpu "[N/A]" 8.6 ubuntu:22.04 "$arch-unknown-linux-gnu" # unknown driver
gpu 595.99.02 "[N/A]" ubuntu:22.04 "$arch-unknown-linux-gnu" # unknown GPU

# A damaged download is refused.
broken=$(mktemp -d)
cp "$release"/* "$broken"
for f in "$broken"/*.tar.gz; do echo x >> "$f"; done
if docker run --rm -v "$broken":/release:ro -v "$repo":/repo:ro -e ICARUS_FROM=/release ubuntu:22.04 \
    sh /repo/install.sh 2> "$broken/log"; then
    echo "FAILED: a damaged archive was installed"
    exit 1
fi
grep -q 'is damaged' "$broken/log"
rm -rf "$broken"
echo "ok  a damaged archive is refused"
