#!/bin/bash
# Flow123d in Docker (the image is pinned here).
#   flow123d.sh <flow123d args>          run Flow123d in the current directory
#   flow123d.sh --start-container NAME   start a long-running container (datagen run does this)
#   flow123d.sh --stop-container NAME
# With FLOW123D_CONTAINER=NAME set, a run is a `docker exec` into that container (~0.1 s).
# Without it, every run starts its own container (~5 s, and the Docker daemon does not start
# containers in parallel: 16 at once take ~30 s).
IMAGE="flow123d/ci-gnu:4.0.3dev_9e91fe"
MOUNT="/home/sarka/doktorat"   # the only host directory the container sees

case "$1" in
  --start-container)
    exec docker run -d --rm --network none --name "$2" -v "$MOUNT:$MOUNT" "$IMAGE" sleep infinity ;;
  --stop-container)
    exec docker rm -f "$2" ;;
esac

if [ -n "$FLOW123D_CONTAINER" ]; then
  exec docker exec --user "$(id -u):$(id -g)" -e MALLOC_PERTURB_=255 -w "$PWD" \
       "$FLOW123D_CONTAINER" flow123d "$@"
fi
exec docker run --rm --network none -e MALLOC_PERTURB_=255 -e uid="$(id -u)" -e gid="$(id -g)" \
     -v "$MOUNT:$MOUNT" -w "$PWD" "$IMAGE" flow123d "$@"
