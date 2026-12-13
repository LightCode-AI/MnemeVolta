#!/usr/bin/env bash
# Only deactivate the unmodified example unit; never change other services.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ $EUID == 0 && $PWD == /opt/qwen4-volta && $# == 0 ]] || exit 2
cmp deploy/qwen4-volta.service /etc/systemd/system/qwen4-volta.service
systemctl disable --now qwen4-volta.service
echo 'Example service disabled; build, model, and unit file retained.'
