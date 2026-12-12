#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
probe=${1:-/mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/artifacts/board_diagnosis_20261119/capture_probe}
inc=$probe/deps/mpp/include
tmp=$(mktemp -d)
trap 'rm -f "$tmp/session" "$tmp/vision"; rmdir "$tmp"' EXIT
gcc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror \
    -I"$probe/generated" -I"$inc" -I"$inc/comm" -I"$inc/ioctl" \
    "$here/../kpu_session.c" "$here/fake_pm.c" -Wl,--wrap=open,--wrap=ioctl -o "$tmp/session"
printf '%s\n' '#!/bin/sh' 'echo "CHILD $*"' 'exit "${CHILD_RC:-0}"' > "$tmp/vision"
chmod +x "$tmp/vision"
check() {
    expected=$1
    shift
    rc=0
    log=$("$tmp/session" "$tmp/vision" "$@" </dev/null) || rc=$?
    [[ $rc == "$expected" ]] || { echo "$log"; exit 1; }
}
check 0 control
[[ $log == *'KPU_AFTER profile=2 ret=0'* && $log == *'CHILD control'* ]]
for mode in control camera-only; do
    profile=2
    for mhz in 200 400 800; do
        check 0 "$mode" "$mhz" 7200
        [[ $log == *"KPU_AFTER profile=$profile ret=0"* &&
           $log == *"CHILD $mode $mhz 7200"* &&
           $log == *'K1SESSION_RESTORE ret=0 verify_ret=0 profile=0'* ]]
        profile=$((profile-1))
    done
done
for args in 'control invalid 1' 'control 0 1' 'control 400' 'camera-only' \
            'camera-only 800 0' 'control 400 7201' 'control 200 9x' 'other 400 60'; do
    check 5 $args
    [[ $log != *KPU_SET* ]]
done
BAD_READBACK=1 check 6 control 400 5
[[ $log != *K1SESSION_CHILD* && $log == *'K1SESSION_RESTORE ret=0 verify_ret=0 profile=0'* ]]
BAD_RESTORE=1 check 9 control 200 5
CHILD_RC=4 check 4 control 400 5
[[ $log != *K1SESSION_RESTART* ]]
echo 'session tests passed'
