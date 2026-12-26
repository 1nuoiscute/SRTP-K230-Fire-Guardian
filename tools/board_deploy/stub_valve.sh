#!/bin/sh
set -eu
printf '%s %s\n' "$(date +%s)" "$1" >> "${STUB_LOG:?}"
