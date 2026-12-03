#!/bin/bash
# Clone the converter tools into $TOOLS (small). The Python packages they need are in the
# single "grace" env (envs/setup_grace_env.sh), so no separate prep env is built any more.
# Run on a login node:  bash data_prep/setup_prep_env.sh
set -euo pipefail
source "$(dirname "$0")/paths.sh"
cd "$TOOLS"
[ -d mmsegmentation ] || git clone --depth 1 --branch v1.2.2 https://github.com/open-mmlab/mmsegmentation.git
[ -d ProxyCLIP ]      || git clone https://github.com/mc-lan/ProxyCLIP.git
git -C ProxyCLIP checkout -q 361e1734ab262db564eba59d1b5d9643a2134330
echo "tools ready in $TOOLS (ProxyCLIP $(git -C ProxyCLIP rev-parse --short HEAD))"
