#!/bin/sh
set -eu
cd "$(dirname "$0")"
source_dir=$PWD
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1
for test in test_dual_vision test_owner_sanitize; do
    g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie \
        -Wall -Wextra -Werror -ffp-contract=off -DSRTP_HOST_TEST -pthread "$source_dir/dual_vision.cc" "$source_dir/$test.cc" -o "$test"
    "./$test"
    echo "$test PASS"
done
