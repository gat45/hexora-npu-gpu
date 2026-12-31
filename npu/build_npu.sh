#!/bin/sh
set -eu
# One v81 recipe and one set of ABI features. Output must be a new directory.
exec sh "$(dirname "$0")/build_provenance_v81.sh" "${1:?new output directory required}"
