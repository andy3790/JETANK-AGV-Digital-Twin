#!/bin/bash
# Internal child of the single-use field coordinator. No service/autostart.
set -euo pipefail
mount="${JETANK_CONTAINER_ROOT:?Set the absolute project mount inside the container}"
container="${JETANK_CONTAINER:-jetbot_jupyter}"
case "$mount" in /*) ;; *) echo "Absolute container path required" >&2; exit 2 ;; esac
case "$container" in -*|*[!a-zA-Z0-9_.-]*|"") exit 2 ;; esac
cd "${JETANK_AGV_ROOT:-$HOME/PJT}"
tag=$1
[[ $4 =~ ^(0\.[4-9][0-9]?|1\.0)$ ]]
[[ $tag =~ ^[A-Za-z0-9]{1,40}$ && $2 == --onsite-spotter ]]
test -s "phase11/$tag.route"
test -s "phase11/$tag.watch"
test ! -e "phase11/$tag.done"
test ! -e "phase11/$tag-motor.log"
test ! -e "phase11/$tag-view.log"
test -f jetson9d/road.engine
sudo -n true
if sudo -n fuser /dev/i2c-1 /dev/video0 || grep -aq jetank-road-motors /proc/net/unix; then exit 1; fi
# Keep the 9B lock in this child as well, including when the parent is lost.
[[ $3 =~ ^[0-9]+$ && /proc/$$/fd/$3 -ef edge9b/bridge.lock ]]
flock -n "$3"
uid=$(id -u)
camera=$(stat -c %g /dev/video0)
motor=$(stat -c %g /dev/i2c-1)
boot='import importlib.util,sys,types,runpy; pkg=types.ModuleType("jetbot");pkg.__path__=list(importlib.util.find_spec("jetbot").submodule_search_locations);sys.modules["jetbot"]=pkg;from jetbot.robot import Robot;pkg.Robot=Robot;runpy.run_path("agv_system/phase12/worker.py",run_name="__main__")'
sudo -n docker exec -u "$uid:$camera" -w "$mount/phase11" \
  -e "PYTHONPATH=$mount/jetson9d" -e OPENBLAS_NUM_THREADS=1 -e CUDA_CACHE_DISABLE=1 \
  "$container" timeout --signal=TERM 112s python3 -B -u ../agv_system/phase12/worker.py camera "$4" "$tag" \
  2>"phase11/$tag-view.log" | grep -E --line-buffered '^(ROAD|PIVOT|RESUME) ' | {
    rc=0
    sudo -n docker exec -i -u "$uid:$motor" -w "$mount" -e OPENBLAS_NUM_THREADS=1 \
      -e PYTHONDONTWRITEBYTECODE=1 "$container" timeout --signal=TERM 108s python3 -B -u \
      -c "$boot" road --onsite-spotter "$(python3 -c 'import time;print(time.monotonic())')" \
      "$4" "$tag" 2>"phase11/$tag-motor.log" || rc=$?
    cat >/dev/null
    exit "$rc"
  }
