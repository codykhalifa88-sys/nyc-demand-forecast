#!/usr/bin/env bash
# Builds the serving zip without Docker.
#
# Three flags carry all the weight here, each for a reason found by measuring
# rather than reading docs (see docs/evidence/02):
#
#   --no-deps       `pip install lightgbm` pulls scipy AND scikit-learn
#                   transitively -> 273MB, which EXCEEDS Lambda's 250MB
#                   unzipped limit. sklearn is only needed for the
#                   LGBMRegressor wrapper; the handler uses Booster directly,
#                   so naming the closure explicitly drops ~50MB.
#
#   --platform manylinux_2_28_x86_64
#                   NOT manylinux2014. LightGBM 4.7 only publishes
#                   manylinux_2_28 wheels, so the older tag silently resolves
#                   to lightgbm 3.3.5 with pip reporting success -- a real
#                   train/serve version-skew hazard. Lambda's python3.12
#                   runtime is Amazon Linux 2023 (glibc 2.34+), so 2_28 is
#                   correct.
#
#   --only-binary=:all:
#                   Never build from source; there is no compiler here.
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD_DIR="build/lambda"
ZIP_PATH="build/lambda.zip"
PLATFORM="manylinux_2_28_x86_64"

rm -rf "$BUILD_DIR" "$ZIP_PATH"
mkdir -p "$BUILD_DIR"

pip install --quiet --no-deps --platform "$PLATFORM" --only-binary=:all: \
    --target "$BUILD_DIR" -r requirements-serving.txt

# Strip what the runtime never reads. NOTE: scipy's tests only -- numpy's must
# stay. scipy._lib.array_api_compat does `from numpy import *`, which imports
# numpy.testing, which imports numpy._core.tests._natype. Deleting numpy's
# tests makes the package fail at import.
find "$BUILD_DIR" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$BUILD_DIR/scipy" -type d -name tests -prune -exec rm -rf {} + 2>/dev/null || true
rm -rf "$BUILD_DIR"/*.dist-info "$BUILD_DIR"/bin "$BUILD_DIR"/lightgbm/dask.py 2>/dev/null || true

# The handler itself, once it exists (week 4).
if [ -d serving ]; then
    cp -r serving "$BUILD_DIR/" 2>/dev/null || true
fi

( cd "$BUILD_DIR" && zip -qr "../../$ZIP_PATH" . )

UNZIPPED_MB=$(du -sm "$BUILD_DIR" | cut -f1)
ZIPPED_MB=$(du -sm "$ZIP_PATH" | cut -f1)
echo "unzipped: ${UNZIPPED_MB} MB   zipped: ${ZIPPED_MB} MB"

# Hard gate. 250MB unzipped is the limit that actually binds; the 50MB zipped
# ceiling applies only to direct upload, and this deploys via S3.
if [ "$UNZIPPED_MB" -ge 250 ]; then
    echo "FAIL: unzipped ${UNZIPPED_MB} MB exceeds Lambda's 250 MB limit" >&2
    exit 1
fi
echo "OK: within Lambda limits"
