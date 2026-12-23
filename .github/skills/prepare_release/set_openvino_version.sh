#!/bin/bash
# Pin OpenVINO in constraints.txt and tracked requirements*.txt files.
# Configure the nightly index only in pyproject.toml for pre-release versions (rcN / devN).
#
# Usage: .github/skills/prepare_release/set_openvino_version.sh <openvino_version>
#   e.g. .github/skills/prepare_release/set_openvino_version.sh 2026.5.0rc1
#        .github/skills/prepare_release/set_openvino_version.sh 2026.5.0
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <openvino_version>" >&2
    exit 1
fi

VERSION="$1"
NIGHTLY_URL="https://storage.openvinotoolkit.org/simple/wheels/nightly"

if [[ "$VERSION" =~ (rc|dev) ]]; then
    PRERELEASE=1
else
    PRERELEASE=0
fi

cd "$(git rev-parse --show-toplevel)"

FILES=$(git ls-files 'constraints.txt' '**/requirements*.txt' | xargs grep -l '^openvino==' || true)

for f in $FILES; do
    sed -i -E "\#^--extra-index-url ${NIGHTLY_URL}( --pre)?\$#d" "$f"
    sed -i -E "s#^openvino==.*#openvino==${VERSION}#" "$f"
    echo "updated $f"
done

if grep -Fxq -e "extra-index-url = [\"${NIGHTLY_URL}\"]" -e "url = \"${NIGHTLY_URL}\"" pyproject.toml; then
    sed -i '/^\[tool.uv\]$/,/^$/d' pyproject.toml
fi

if [[ $PRERELEASE -eq 1 ]]; then
    if grep -q '^\[tool.uv\]$' pyproject.toml; then
        echo "Cannot add nightly index: pyproject.toml already contains [tool.uv]" >&2
        exit 1
    fi
    sed -i '/^\[tool.setuptools.dynamic\]/i [tool.uv]\
prerelease = "allow"\
index-strategy = "unsafe-best-match"\
[[tool.uv.index]]\
url = "'"${NIGHTLY_URL}"'"\
' pyproject.toml
    echo "added nightly uv index to pyproject.toml"
fi

echo "OpenVINO version set to ${VERSION} (prerelease=${PRERELEASE})"
