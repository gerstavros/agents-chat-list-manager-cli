#!/usr/bin/env bash
# Builds .deb, .rpm, Arch package and AUR metadata for a release.
# Usage: packaging/linux/build_packages.sh VERSION
set -euo pipefail
cd "$(dirname "$0")/../.."
VERSION="${1:?usage: build_packages.sh VERSION}"
VERSION="${VERSION#v}"
PKG="agents-chat-list-manager-cli"
BIN="chatlistctl"
REPO="agents-chat-list-manager-cli"
BIN_SRC="dist/${BIN}"
if [ ! -x "$BIN_SRC" ]; then
    echo "error: missing $BIN_SRC (run ./build.sh first)" >&2
    exit 1
fi
OUT="dist/packages"
rm -rf "$OUT"
mkdir -p "$OUT"
SHA256="$(sha256sum "$BIN_SRC" | awk '{print $1}')"
SOURCE_URL="https://github.com/gerstavros/${REPO}/releases/download/v${VERSION}/${BIN}"

# ---- .deb ----
DEB_DIR="$(mktemp -d)"
trap 'rm -rf "$DEB_DIR" "${RPM_TOP:-}"' EXIT
install -Dm755 "$BIN_SRC" "$DEB_DIR/usr/bin/${BIN}"
mkdir -p "$DEB_DIR/DEBIAN"
cat > "$DEB_DIR/DEBIAN/control" <<EOF
Package: ${PKG}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: amd64
Maintainer: GerStavros <noreply@gerstavros.com>
Depends: libc6, zstd
Description: AI Agents Chat List Manager (CLI/TUI) - manage AI coding agent conversations
 Unified CLI/TUI to list, search, view, rename, copy, open, export and
 delete conversations from Claude Code, Codex, Qwen Code, codewhale-tui,
 opencode and Zed, locally or over SSH.
EOF
dpkg-deb --root-owner-group --build "$DEB_DIR" "$OUT/${PKG}_${VERSION}_amd64.deb"
rm -rf "$DEB_DIR"

# ---- .rpm ----
RPM_TOP="$(mktemp -d)"
mkdir -p "$RPM_TOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS,BUILDROOT}
SPEC="$RPM_TOP/SPECS/${PKG}.spec"
cat > "$SPEC" <<EOF
%global debug_package %{nil}
Name: ${PKG}
Version: ${VERSION}
Release: 1
Summary: AI Agents Chat List Manager (CLI/TUI)
License: custom
BuildArch: x86_64
AutoReqProv: no
Requires: glibc, zstd
%description
AI Agents Chat List Manager (CLI/TUI) - manage conversations from Claude Code, Codex, Qwen Code, codewhale-tui, opencode and Zed from the terminal, locally or over SSH.
%install
mkdir -p %{buildroot}/usr/bin
install -m 755 ${PWD}/${BIN_SRC} %{buildroot}/usr/bin/${BIN}
%files
/usr/bin/${BIN}
EOF
rpmbuild --define "_topdir $RPM_TOP" -bb "$SPEC" >/dev/null
cp "$RPM_TOP/RPMS/x86_64/${PKG}-${VERSION}-1.x86_64.rpm" "$OUT/"
rm -rf "$RPM_TOP"
RPM_TOP=""

# ---- Arch package ----
bash packaging/linux/build_arch_pkg.sh "$VERSION" "$BIN_SRC"

# ---- AUR (binary package) PKGBUILD + .SRCINFO ----
sed -e "s|@PKGVER@|${VERSION}|g" \
    -e "s|@SOURCE_URL@|${SOURCE_URL}|g" \
    -e "s|@SHA256@|${SHA256}|g" \
    packaging/linux/PKGBUILD.aur.in > "$OUT/PKGBUILD"
cat > "$OUT/.SRCINFO" <<EOF
pkgbase = ${PKG}-bin
	pkgdesc = AI Agents Chat List Manager (CLI/TUI) - manage AI coding agent conversations from the terminal
	pkgver = ${VERSION}
	pkgrel = 1
	url = https://github.com/gerstavros/${REPO}
	arch = x86_64
	license = custom
	depends = zstd
	provides = ${PKG}
	conflicts = ${PKG}
	options = !strip
	source_x86_64 = ${SOURCE_URL}
	sha256sums_x86_64 = ${SHA256}

pkgname = ${PKG}-bin
EOF
tar -czf "$OUT/${PKG}-bin-${VERSION}.aur.tar.gz" -C "$OUT" PKGBUILD .SRCINFO
rm -f "$OUT/PKGBUILD" "$OUT/.SRCINFO"
echo "Packages built in $OUT:"
ls -lh "$OUT"
