#!/bin/bash
# Host only. Keep trial names distinct from all files used by the boot controller.
set -euo pipefail
cd "${1:?usage: package_trial.sh BUILD_DIRECTORY}"
mkdir -p trial
pack() {
    xz --lzma2=dict=128KiB -c "$1" > "trial/$2.xz"
    xz -dc "trial/$2.xz" | cmp - "$1"
    printf '%s  %s\n' "$(sha256sum "$1" | cut -d' ' -f1)" "$2"
}
{
    pack low200.elf qa_session.elf
    pack single_owner_vision.elf qa_vision.elf
    pack frequency_probe.elf qa_probe.elf
} > trial/qa.sha256
cat trial/qa.sha256
