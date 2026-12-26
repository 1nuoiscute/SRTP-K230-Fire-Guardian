#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
die(){ echo "REFUSED $*" >&2; exit 1; }
root=${FIELD_TEST_ROOT:-}
case "$root" in
    "") ;;
    /tmp/m9-test-*) [ "$(cd "$root" && pwd -P)" = "$root" ] || die root ;;
    *) die root ;;
esac
task=${1:---dry-run}
base=$root/tmp/m9-field
share=$root/sharefs/srtp_clean
demo=$share/demo_last640_20261124
key=$share/key_controls
status=$share/ui_overlay/status_ram
conf=$root/etc/srtp_fireguard.conf
init=$root/etc/init.d/S96srtp_fire_guard
launch=$root/usr/bin/srtp_fire_guard_launch
targets="$demo/single_owner_vision.elf $demo/last640.kmodel $demo/last640.kmodel.sha256
$key/fire_guard.sh $key/fire_guard.awk $key/valve_ctl.sh $key/relay_gpio.sh
$key/stub_valve.sh $key/mqtt_hook.sh $conf $init $launch"
[ -d "$demo" ] && [ -d "$key" ] || die mounts
[ ! -L "$base" ] || die symlink
mkdir -p "$base"
mkdir "$base/lock" || die busy
pid=
stop(){
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || :
        wait "$pid" || :
        pid=
    fi
}
trap 'stop; rm -f "$base/lock/stub"; rmdir "$base/lock"' EXIT
trap 'exit 1' INT TERM HUP
if [ -z "$root" ]; then
    list=$(ps w) || die ps
    echo "$list" | grep -E '[f]ire_guard.sh run|[f]ire_guard.awk|[s]rtp_fire_guard_launch' && die guard-running
fi
for dest in $targets; do
    [ ! -L "$dest" ] || die "$dest"
    [ ! -e "$dest" ] || [ -f "$dest" ] || die "$dest"
done
install_one(){
    tmp=$2.m9.$$
    [ ! -e "$tmp" ] && [ ! -L "$tmp" ] || die tmp
    cp -p "$1" "$tmp"
    if [ "$3" != keep ]; then chmod "$3" "$tmp"; fi
    mv -f "$tmp" "$2"
    cmp "$1" "$2" || die "$2"
}
if [ -f "$base/latest" ]; then
    id=$(cat "$base/latest")
    case "$id" in ""|*[!0-9-]*) die id;; esac
    b=$base/$id
    [ -d "$b" ] || die backup
    (cd "$b"; sha256sum -c backup.sha)
    for dest in $targets; do
        name=${dest##*/}
        if [ ! -f "$b/$name" ]; then name=$name.absent; fi
        (cd "$b"; grep -Fx "$(sha256sum "$name")" backup.sha >/dev/null) || die backup
    done
    if [ "$task" = rollback ]; then
        for dest in $targets; do
            name=${dest##*/}
            if [ -f "$b/$name.absent" ]; then
                rm -f "$dest"
                [ ! -e "$dest" ] || die restore
            else
                install_one "$b/$name" "$dest" keep
            fi
        done
        for dest in $targets; do
            name=${dest##*/}
            if [ -f "$b/$name" ]; then
                hash=$(sha256sum "$b/$name")
                echo "${hash%% *}  $dest" | sha256sum -c -
            fi
        done
        rm "$base/latest"
        echo RESTORED
        exit 0
    fi
    case "$task" in check|live) ;; *) die rollback-first;; esac
else
    [ "$task" = --dry-run ] || die no-backup
fi
files="single_owner_vision.elf v25.kmodel v24.kmodel fire_guard.sh fire_guard.awk srtp_fireguard.conf S96srtp_fire_guard srtp_fire_guard_launch valve_ctl.sh relay_gpio.sh k230_stage_and_rollback.sh mqtt_hook.sh stub_valve.sh GUIDE.md BUNDLE_MANIFEST.json"
for f in $files BYTES.txt; do
    [ -f "$f" ] && [ ! -L "$f" ] || die "$f"
    actual=$(sha256sum "$f")
    grep -Fx "$actual" SHA256SUMS.txt >/dev/null || die "sha256 $f"
    if [ "$f" != BYTES.txt ]; then
        grep -Fx "$(wc -c < "$f" | awk '{print $1}') $f" BYTES.txt >/dev/null || die "bytes $f"
    fi
done
sha256sum -c SHA256SUMS.txt
if [ "$task" = --dry-run ]; then
    model=${2:-v25}
    case "$model" in v24|v25) ;; *) die model;; esac
    roi=$(awk -F= '
        NR==1 && $0=="VIS_ENABLE=1" {ok=1;next}
        NR==2 && $1=="VIS_ROI" && NF==2 && split($2,a,",")==4 {
            for(i=1;i<=4;i++) if(a[i]!~/^[01]([.][0-9]+)?$/ || a[i]+0>1)exit 1
            if(a[1]+0<a[3]+0 && a[2]+0<a[4]+0) value=$2
        }
        END{if(!ok || NR!=2 || !value)exit 1; print value}' "$root/tmp/roi.conf") || die ROI
    id=$(date +%Y%m%d-%H%M%S)-$$
    b=$base/$id
    mkdir "$b"
    for dest in $targets; do
        name=${dest##*/}
        if [ -f "$dest" ]; then cp -p "$dest" "$b/$name"; cmp "$dest" "$b/$name"
        else : > "$b/$name.absent"; fi
    done
    (cd "$b"; sha256sum * > backup.sha; sha256sum -c backup.sha)
    echo "$id" > "$base/pointer"
    mv "$base/pointer" "$base/latest"
    hash=$(sha256sum "$model.kmodel")
    echo "${hash%% *}  last640.kmodel" > "$b/sidecar"
    cp srtp_fireguard.conf "$b/dry"
    printf '\nVIS_ROI=%s\nVIS_ENABLE=1\nVIS_FILE=%s/vision.v2\nMQTT_HOOK=\n' "$roi" "$status" >> "$b/dry"
    printf 'VALVE=%s/stub_valve.sh\nexport STUB_LOG=%s/commands\n' "$key" "$b" >> "$b/dry"
    install_one "$b/dry" "$conf" 644
    for f in stub_valve.sh fire_guard.awk fire_guard.sh mqtt_hook.sh valve_ctl.sh relay_gpio.sh; do
        install_one "$f" "$key/$f" 755
    done
    install_one srtp_fire_guard_launch "$launch" 755
    install_one S96srtp_fire_guard "$init" 755
    install_one "$model.kmodel" "$demo/last640.kmodel" 644
    install_one "$b/sidecar" "$demo/last640.kmodel.sha256" 644
    install_one single_owner_vision.elf "$demo/single_owner_vision.elf" 755
    sha256sum $targets > "$b/installed.sha"
    echo "STUB $model backup=$b ; start RT vision then run check"
    exit 0
fi
if [ "$task" = live ]; then
    [ -z "$root" ] && [ "${2:-}" = CONFIRM ] || die confirmation
fi
sha256sum -c "$b/installed.sha"
cap=$b/capture
if [ -d "$cap" ]; then mv "$cap" "$b/previous-$(date +%s)-$$"; fi
mkdir "$cap"
ln -s "$cap" "$base/lock/stub"
cp "$b/sidecar" "$cap/model.sha256"
grep '^VIS_ROI=' "$conf" > "$cap/roi.txt"
export STATUS=$status/status.txt CONF=$conf LOG=$cap/fire_guard.log STATE=$cap/state EVENT_QUEUE=$cap/queue
: > "$LOG"
: > "$cap/vision.v2"
: > "$cap/clock"
sh "$key/fire_guard.sh" run </dev/null &
pid=$!
prefix=$(cut -c1-16 "$demo/last640.kmodel.sha256")
i=0
while [ "$i" -lt 100 ]; do
    sleep 0.1
    kill -0 "$pid" || die guard
    frame=$(cat "$status/vision.v2")
    echo "$frame" >> "$cap/vision.v2"
    awk '{print $1}' /proc/uptime >> "$cap/clock"
    i=$((i+1))
done
stop
[ -s "$LOG" ] && [ -s "$b/commands" ] || die no-events
awk '/"fault":""/ && /"vision":""/ && /"level":"NORMAL"/ && /"valve":"open"/ {next} {exit 1}' "$LOG" || die alarm
awk -v model="$prefix" '
    NR==FNR{t[NR]=$1;next}
    $1!="SRTP_VIS2" || ("x" $9)!=("x" model) || $5!=1280 || $6!=720 {exit 1}
    FNR==1 {session=$2; first=t[1]}
    $2!=session || $3<seq || ($3>seq && count && ($4<=stamp || $4-stamp>500)) {exit 1}
    $3>seq && count && t[FNR]-seen>0.5 {exit 1}
    $3>seq {seq=$3; stamp=$4; count++; seen=t[FNR]}
    t[FNR]-seen>0.5 {exit 1}
    END{if(FNR!=100 || t[100]<=first)exit 1; fps=(count-1)/(t[100]-first);
        print "observed FPS",fps; if(fps<4)exit 1}' "$cap/clock" "$cap/vision.v2" || die refresh
echo "STUB PASS $cap"
if [ "$task" = live ]; then
    rm "$base/lock/stub"
    sha256sum -c "$b/installed.sha"
    sed '/^VALVE=/d' "$conf" > "$b/live.conf"
    export CONF=$b/live.conf VALVE=$key/valve_ctl.sh LOG=/tmp/fire_guard.log STATE=/tmp/fire_guard.state
    export EVENT_QUEUE=$root/tmp/fire_guard.queue
    sh "$key/fire_guard.sh" run </dev/null &
    pid=$!
    wait "$pid"
fi
