#!/bin/bash
# Run once on the AGV host with a new shared session ID. No autostart.
set -euo pipefail
mount="${JETANK_CONTAINER_ROOT:?Set the absolute project mount inside the container}"
container="${JETANK_CONTAINER:-jetbot_jupyter}"
case "$mount" in /*) ;; *) echo "Absolute container path required" >&2; exit 2 ;; esac
case "$container" in -*|*[!a-zA-Z0-9_.-]*|"") exit 2 ;; esac
cd "${JETANK_AGV_ROOT:-$HOME/PJT}/edge9b"
[[ ${1:-} == --onsite-spotter && ${2:-} =~ ^[0-9a-f]{32}$ && ${3:-} =~ ^[0-9.]+$ ]]
session=$2
pi=$3
ip=$(ip route get "$pi" | awk '{for(i=1;i<=NF;i++) if ($i=="src") {print $(i+1); exit}}')
test -n "$ip"
test -s ../jetson9d/road.engine
test -f ../agv_system/phase12/worker.py
test -s agv_system/jetson/field_pad.py
sudo -n true
flock -n bridge.lock true
if sudo -n fuser /dev/i2c-1 /dev/video0 || grep -aq jetank-road-motors /proc/net/unix; then
    echo "Another controller is active" >&2
    exit 1
fi
uid=$(id -u)
video=$(stat -c %g /dev/video0)
i2c=$(stat -c %g /dev/i2c-1)
[[ $uid != 0 && $video != "$i2c" ]]
common=(-w "$mount/edge9b" -e "JETANK_BROKER_PORT=${JETANK_BROKER_PORT:-1883}" -e "JETANK_VIDEO_PORT=${JETANK_VIDEO_PORT:-8089}"
         -e OPENBLAS_NUM_THREADS=1 -e CUDA_CACHE_DISABLE=1
        -e "JETANK_FIELD_SESSION=$session" -e PYTHONDONTWRITEBYTECODE=1)
sudo -n docker exec -d -u "$uid:$video" "${common[@]}" "$container" sh -c '
    exec 9>bridge.lock
    flock -n 9 || exit 1
    test ! -w /dev/i2c-1 || exit 1
    echo $$ >bridge.pid
    exec python3 -B -u -m agv_system.jetson.bridge --field-pad --broker "$1" --video-ip "$2" >bridge.log 2>&1
' sh "$pi" "$ip"
sudo -n docker exec -d -u "$uid:$i2c" "${common[@]}" "$container" sh -c '
    echo $$ >field.pid
    exec python3 -B -u -m agv_system.jetson.field_pad --onsite-spotter >field.log 2>&1
'
echo "Check bridge.log for FIELD ready and broker online before opening Qt."
