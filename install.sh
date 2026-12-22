#!/bin/sh
# Installs ICARUS2 (the `icarus` command) with one line:
#
#   curl -fsSL https://github.com/DSIMB/ICARUS2/releases/latest/download/install.sh | sh
#
# It looks at the system, the processor, the C library and the NVIDIA driver, downloads the build made for them,
# checks its SHA-256, tries it, and puts one file, `icarus`, in ~/.local/bin (/usr/local/bin for root). Run the
# same line again to update.
#
# Options go after `sh -s --`; each has an environment variable:
#   --version X.Y.Z    ICARUS_VERSION=X.Y.Z       this release instead of the latest
#   --dir DIR          ICARUS_INSTALL_DIR=DIR     put `icarus` there
#   --cpu, --gpu       ICARUS_BUILD=cpu|gpu       choose the build instead of letting the script choose
#   --no-modify-path   ICARUS_NO_MODIFY_PATH=1    leave the shell's start-up file alone
#   --dry-run                                     say what would be installed, and stop
#
# Without access to GitHub (a cluster node, for example): copy a release's files to a folder, then
#   ICARUS_FROM=/path/to/folder sh install.sh
set -eu

REPO=DSIMB/ICARUS2
DOCS=https://github.com/$REPO/wiki/Installation

# What the builds with GPU support ask of the machine.
MIN_GLIBC=2.28
MIN_DRIVER=580
MIN_COMPUTE=7.5

say() { printf '%s\n' "$*" >&2; }
row() { printf '  %-9s %s\n' "$1" "$2" >&2; }
die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}
have() { command -v "$1" > /dev/null 2>&1; }

# at_least 2.35 2.28: the first version is the second or a later one (major and minor numbers)
at_least() {
    a=${1%%.*} b=${2%%.*}
    [ "$a" -gt "$b" ] && return 0
    [ "$a" -lt "$b" ] && return 1
    case $1 in *.*) a=${1#*.} ;; *) a=0 ;; esac
    case $2 in *.*) b=${2#*.} ;; *) b=0 ;; esac
    [ "${a%%.*}" -ge "${b%%.*}" ]
}

# fetch SOURCE FILE: a https address, or a path when the release's files are in a local folder
fetch() {
    case $1 in
        http://* | https://*)
            if have curl; then
                case $1 in https:*) set -- "$1" "$2" --proto =https --tlsv1.2 ;; esac
                from=$1 to=$2
                shift 2
                curl -fsSL --retry 3 "$@" -o "$to" "$from"
            elif have wget; then
                wget -q -O "$2" "$1"
            else
                die "this script needs curl or wget"
            fi
            ;;
        *) cp "$1" "$2" ;;
    esac
}

sha256() {
    if have sha256sum; then
        sha256sum "$1" | cut -d ' ' -f 1
    elif have shasum; then
        shasum -a 256 "$1" | cut -d ' ' -f 1
    elif have openssl; then
        openssl dgst -sha256 "$1" | sed 's/.* //'
    fi
}

# OS and ARCH, in the words of the release files
find_machine() {
    OS=$(uname -s)
    ARCH=$(uname -m)
    case $OS in
        Linux) ;;
        Darwin)
            # a shell under Rosetta calls an Apple Silicon Mac x86_64
            if [ "$(sysctl -n sysctl.proc_translated 2> /dev/null || echo 0)" = 1 ]; then ARCH=arm64; fi
            ;;
        MINGW* | MSYS* | CYGWIN* | Windows_NT)
            die "on Windows, ICARUS2 runs in WSL: type 'wsl --install' in PowerShell, open Ubuntu, and run this line there"
            ;;
        *) die "there is no ready-made build for $OS; to build ICARUS2 from source, see $DOCS" ;;
    esac
    case $ARCH in
        x86_64 | amd64) ARCH=x86_64 ;;
        aarch64 | arm64) ARCH=aarch64 ;;
        *) die "there is no ready-made build for $ARCH processors; to build ICARUS2 from source, see $DOCS" ;;
    esac
}

# GLIBC: the version of the GNU C library, empty where there is none (Alpine, for example)
find_glibc() {
    GLIBC=$(getconf GNU_LIBC_VERSION 2> /dev/null | sed -n 's/^glibc \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p') || GLIBC=
    if [ -z "$GLIBC" ]; then
        GLIBC=$(ldd --version 2>&1 | sed -n '1s/.* \([0-9][0-9]*\.[0-9][0-9]*\)[^ ]*$/\1/p') || GLIBC=
    fi
}

# GPU (its name), DRIVER and COMPUTE (its compute capability) of the first NVIDIA GPU, empty without one
find_gpu() {
    GPU='' DRIVER='' COMPUTE=''
    smi=nvidia-smi
    have "$smi" || smi=/usr/lib/wsl/lib/nvidia-smi
    have "$smi" || return 0
    line=$("$smi" --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2> /dev/null | head -n 1) || line=
    case $line in
        *,*,*) COMPUTE=${line##*, } line=${line%, *} ;;
        *)
            # drivers too old to know the compute capability
            line=$("$smi" --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -n 1) || line=
            case $line in *,*) ;; *) return 0 ;; esac
            ;;
    esac
    GPU=${line%, *} DRIVER=${line##*, }
    case $COMPUTE in *[!0-9.]* | .*) COMPUTE='' ;; esac
}

# GPU_NO: why the build with GPU support cannot be used here, empty when it can
check_gpu() {
    GPU_NO=
    case ${DRIVER%%.*} in '' | *[!0-9]*) major=0 ;; *) major=${DRIVER%%.*} ;; esac
    if [ -z "$GPU" ]; then
        GPU_NO="no NVIDIA GPU found"
    elif [ "$major" -lt $MIN_DRIVER ]; then
        GPU_NO="its driver is ${DRIVER:-unknown}, the GPU build needs $MIN_DRIVER or later"
    elif ! at_least "${COMPUTE:-0}" $MIN_COMPUTE; then
        GPU_NO="its compute capability is ${COMPUTE:-unknown}, the GPU build needs $MIN_COMPUTE or later (RTX 20 series)"
    elif [ -z "$GLIBC" ] || ! at_least "$GLIBC" $MIN_GLIBC; then
        GPU_NO="the GPU build needs glibc $MIN_GLIBC or later"
    fi
}

# TARGET: the build for this machine, and FALLBACK, the static one to use if it does not start
choose_build() {
    FALLBACK=
    if [ "$OS" = Darwin ]; then
        [ "$BUILD" != gpu ] || die "the GPU build is for Linux"
        TARGET=$ARCH-apple-darwin
        return
    fi
    TARGET=$ARCH-unknown-linux-musl
    if [ -n "$GLIBC" ] && at_least "$GLIBC" $MIN_GLIBC; then
        FALLBACK=$TARGET
        TARGET=$ARCH-unknown-linux-gnu
        if [ "$BUILD" = gpu ] || { [ "$BUILD" = auto ] && [ -z "$GPU_NO" ]; }; then TARGET=$TARGET-gpu; fi
    elif [ "$BUILD" = gpu ]; then
        die "the GPU build needs glibc $MIN_GLIBC or later${GLIBC:+, this system has $GLIBC}"
    fi
}

# get_build TARGET: download it, check it, unpack it, put it next to its final place and start it once (fails only
# when it does not start)
get_build() {
    name=icarus-$1.tar.gz
    fetch "$FROM/$name" "$TMP/$name" || die "cannot download $FROM/$name"
    want=$(awk -v f="$name" '$2 == f || $2 == "*" f { print $1 }' "$TMP/SHA256SUMS")
    [ -n "$want" ] || die "$FROM/SHA256SUMS does not list $name"
    got=$(sha256 "$TMP/$name")
    if [ -z "$got" ]; then
        say "warning: no sha256sum, shasum or openssl here: the download was not checked"
    elif [ "$got" != "$want" ]; then
        die "$name is damaged (SHA-256 $got, expected $want): try again"
    fi
    rm -rf "$TMP/x"
    mkdir "$TMP/x"
    tar -xzf "$TMP/$name" -C "$TMP/x" || die "cannot unpack $name"
    # (tried where it will stay: /tmp may forbid running programs)
    cp "$TMP"/x/*/icarus "$NEW" || die "cannot write in $DIR"
    chmod 755 "$NEW"
    VERSION_LINE=$("$NEW" --version 2>&1)
}

# put DIR in the PATH of the next terminals
add_to_path() {
    case ":$PATH:" in *":$DIR:"*) return 0 ;; esac
    if [ -n "${GITHUB_PATH:-}" ]; then
        printf '%s\n' "$DIR" >> "$GITHUB_PATH"
    fi
    # shellcheck disable=SC2016 # $PATH is for the start-up file, not for this script
    line="export PATH=\"$DIR:\$PATH\""
    shell=${SHELL:-}
    case ${shell##*/} in
        zsh) rc=${ZDOTDIR:-$HOME}/.zshrc ;;
        bash) if [ "$OS" = Darwin ]; then rc=$HOME/.bash_profile; else rc=$HOME/.bashrc; fi ;;
        fish) rc=${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/icarus.fish line="fish_add_path \"$DIR\"" ;;
        *) rc=$HOME/.profile ;;
    esac
    say ""
    if [ "$MODIFY_PATH" = 1 ] && ! grep -qsxF "$line" "$rc"; then
        mkdir -p "$(dirname "$rc")"
        printf '\n# ICARUS2\n%s\n' "$line" >> "$rc"
        say "$DIR was added to your PATH in $rc."
        say "Open a new terminal, or type this in the present one:"
    elif [ "$MODIFY_PATH" = 1 ]; then
        say "$rc puts $DIR in your PATH. Open a new terminal, or type this in the present one:"
    else
        say "$DIR is not in your PATH. To use icarus by its name, type:"
    fi
    say "  $line"
}

main() {
    VERSION=${ICARUS_VERSION:-latest}
    DIR=${ICARUS_INSTALL_DIR:-}
    BUILD=${ICARUS_BUILD:-auto}
    MODIFY_PATH=1
    [ -z "${ICARUS_NO_MODIFY_PATH:-}" ] || MODIFY_PATH=0
    DRY_RUN=0
    while [ $# -gt 0 ]; do
        case $1 in
            --version) [ $# -gt 1 ] || die "--version needs a number, such as 2.21.0"; VERSION=$2; shift ;;
            --dir) [ $# -gt 1 ] || die "--dir needs a folder"; DIR=$2; shift ;;
            --cpu) BUILD=cpu ;;
            --gpu) BUILD=gpu ;;
            --no-modify-path) MODIFY_PATH=0 ;;
            --dry-run) DRY_RUN=1 ;;
            *) die "unknown option $1 (the options are --version, --dir, --cpu, --gpu, --no-modify-path and --dry-run)" ;;
        esac
        shift
    done
    case $BUILD in auto | cpu | gpu) ;; *) die "ICARUS_BUILD is $BUILD; it can be cpu or gpu" ;; esac

    if [ -n "${ICARUS_FROM:-}" ]; then
        [ "$VERSION" = latest ] || die "a version cannot be chosen with ICARUS_FROM, which names the files to install"
        FROM=${ICARUS_FROM%/}
    elif [ "$VERSION" = latest ]; then
        FROM=https://github.com/$REPO/releases/latest/download
    else
        FROM=https://github.com/$REPO/releases/download/v${VERSION#v}
    fi
    if [ -z "$DIR" ]; then
        if [ "$(id -u)" = 0 ]; then
            DIR=/usr/local/bin
        else
            [ -n "${HOME:-}" ] || die "HOME is not set: give a folder with --dir"
            DIR=$HOME/.local/bin
        fi
    fi
    # shellcheck disable=SC2088 # (a tilde that the shell did not expand)
    case $DIR in
        *[\"\$\`\\:]*) die "the folder $DIR cannot be put in a PATH: choose one without \", \$, \`, \\ and : in its name" ;;
        /*) ;;
        "~/"*) DIR=$HOME/${DIR#??} ;;
        *) DIR=$PWD/${DIR#./} ;;
    esac

    find_machine
    GLIBC='' GPU='' DRIVER='' COMPUTE='' GPU_NO="no NVIDIA GPU found"
    if [ "$OS" = Linux ]; then
        find_glibc
        find_gpu
        check_gpu
    fi
    choose_build

    say "Installing ICARUS2"
    if [ "$OS" = Linux ]; then
        if [ -n "$GLIBC" ]; then row system "Linux $ARCH, glibc $GLIBC"; else row system "Linux $ARCH, no glibc"; fi
        if [ -n "$GPU" ]; then row GPU "$GPU, driver $DRIVER"; fi
    else
        row system "macOS $ARCH"
    fi
    row build "$TARGET"
    if [ -n "$GPU" ] && [ "$BUILD" = auto ] && [ -n "$GPU_NO" ]; then row "" "(not the GPU build: $GPU_NO)"; fi
    row from "$FROM"
    row folder "$DIR"
    if [ "$DRY_RUN" = 1 ]; then return 0; fi

    for tool in tar gzip; do
        have "$tool" || die "this script needs $tool: install it with your package manager and try again"
    done
    TMP=$(mktemp -d)
    NEW=$DIR/.icarus-new-$$
    trap 'rm -rf "$TMP" "$NEW"' EXIT
    trap 'exit 130' INT TERM
    mkdir -p "$DIR" 2> /dev/null || true
    if [ ! -d "$DIR" ] || [ ! -w "$DIR" ]; then die "cannot write in $DIR: choose another folder with --dir"; fi
    fetch "$FROM/SHA256SUMS" "$TMP/SHA256SUMS" || die "cannot download $FROM/SHA256SUMS"
    if ! get_build "$TARGET"; then
        [ -n "$FALLBACK" ] || die "icarus does not start on this machine: $VERSION_LINE"
        say "  that build does not start here ($VERSION_LINE): taking the static one"
        TARGET=$FALLBACK
        get_build "$TARGET" || die "icarus does not start on this machine: $VERSION_LINE"
    fi
    mv -f "$NEW" "$DIR/icarus"

    say ""
    say "Installed $VERSION_LINE in $DIR"
    add_to_path
    other=$(command -v icarus || true)
    case ":$PATH:" in
        *":$DIR:"*)
            if [ -n "$other" ] && [ "$other" != "$DIR/icarus" ]; then
                say ""
                say "warning: your PATH finds another icarus first: $other"
            fi
            ;;
    esac
    say ""
    say "Try it on two states of adenylate kinase, taken from the PDB:"
    say "  icarus align 4AKE 1AKE"
    case $TARGET in *-gpu) say "Searches use the GPU when you ask for it: ICARUS_GPU=1 icarus search ..." ;; esac
}

# (everything is read before anything runs, so a download cut short does nothing)
main "$@"
