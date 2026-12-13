#!/usr/bin/env bash
# Dedicated GPU host only. Never stop or disable any competing service.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
unit=qwen4-volta.service
target=/etc/systemd/system/$unit
[[ $EUID == 0 && $PWD == /opt/qwen4-volta && $# == 0 ]] || {
    echo 'Use sudo bash deploy/install.sh from /opt/qwen4-volta; see docs/DEPLOY.md.' >&2; exit 2; }
[[ ! -e $target && ! -L $target ]] || { echo 'Refusing to replace an existing unit.' >&2; exit 2; }
id qwenvolta >/dev/null
if systemctl cat "$unit" >/dev/null 2>&1; then echo 'Unit exists, aborting.' >&2; exit 2; fi
systemd-analyze verify "deploy/$unit"
sha256sum --quiet -c work/graph/BUILD.sha256
install -m 0644 "deploy/$unit" "$target"
systemctl daemon-reload
if ! systemctl enable --now "$unit"; then
    systemctl disable --now "$unit"
    echo 'Activation failed. Unit disabled; inspect journalctl before retrying.' >&2
    exit 1
fi
systemctl is-active "$unit"
