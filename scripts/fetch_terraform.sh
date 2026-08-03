#!/usr/bin/env bash
# Fetches a pinned Terraform into bin/, rather than vendoring the 112MB binary
# (GitHub hard-rejects files over 100MB, and a binary in git history is
# permanent). Pinned rather than "latest" so the same config always plans the
# same way.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="${TERRAFORM_VERSION:-1.15.8}"
ARCH="linux_amd64"
DEST="bin/terraform"

if [ -x "$DEST" ] && "$DEST" version | head -1 | grep -q "$VERSION"; then
    echo "terraform $VERSION already present"
    exit 0
fi

mkdir -p bin
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
URL="https://releases.hashicorp.com/terraform/${VERSION}/terraform_${VERSION}_${ARCH}.zip"
echo "fetching $URL"
curl -fsSL -o "$TMP/tf.zip" "$URL"
unzip -qo "$TMP/tf.zip" -d bin/
chmod +x "$DEST"
"$DEST" version | head -1
