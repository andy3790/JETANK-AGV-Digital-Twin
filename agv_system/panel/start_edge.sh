#!/bin/sh
# Run from the Jetson host. No real actuator drivers are included.
set -eu
mount="${JETANK_CONTAINER_ROOT:?Set the absolute project mount inside the container}"
container="${JETANK_CONTAINER:-jetbot_jupyter}"
case "$mount" in /*) ;; *) echo "Absolute container path required" >&2; exit 2 ;; esac
case "$container" in -*|*[!a-zA-Z0-9_.-]*|"") exit 2 ;; esac
cd "${JETANK_AGV_ROOT:-$HOME/PJT}/edge9b"
case "${1:-}" in
  stop|status)
    exec sudo docker exec -u "$(id -u):$(stat -c %g /dev/video0)" -w "$mount/edge9b" "$container" sh -c '
      pid=$(cat bridge.pid)
      case "$pid" in *[!0-9]*|"") exit 1 ;; esac
      grep -aq agv_system.jetson.bridge "/proc/$pid/cmdline" || exit 1
      if [ "$1" = stop ]; then
          kill -TERM "$pid"
          for n in $(seq 1 15); do
              if ! grep -aq agv_system.jetson.bridge "/proc/$pid/cmdline" 2>/dev/null; then exit 0; fi
              sleep 1
          done
          echo "Check bridge.log before restarting" >&2
          exit 1
      else
          echo "9B edge running ($pid)"
      fi
    ' sh "$1" ;;
  start) ;;
  *) echo "Usage: sh start_edge.sh start RPI_IPV4 | stop | status"; exit 2 ;;
esac
pi=${2:?RPi address required}
ip=$(ip route get "$pi" | awk '{for(i=1;i<=NF;i++) if ($i=="src") {print $(i+1); exit}}')
test -n "$ip"
exec sudo docker exec -d -u "$(id -u):$(stat -c %g /dev/video0)" -w "$mount/edge9b" \
    -e "JETANK_BROKER_PORT=${JETANK_BROKER_PORT:-1883}" -e "JETANK_VIDEO_PORT=${JETANK_VIDEO_PORT:-8089}" \
    -e OPENBLAS_NUM_THREADS=1 -e CUDA_CACHE_DISABLE=1 "$container" sh -c '
      exec 9>bridge.lock
      flock -n 9 || exit 1
      echo $$ >bridge.pid
      test ! -w /dev/i2c-1 || exit 1
      exec python3 -B -u -m agv_system.jetson.bridge --mock-pad --broker "$1" --video-ip "$2" >bridge.log 2>&1
    ' sh "$pi" "$ip"
