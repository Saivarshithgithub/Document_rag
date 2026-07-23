#!/bin/bash
set -e

IMAGES=(
  "python:3.12-slim"
)

echo "Downloading images"

for IMAGE in "${IMAGES[@]}"; do
    echo "Processing: $IMAGE"
    docker pull $IMAGE
    minikube image load $IMAGE
    echo "Successfully loaded!"
done

echo "Images loaded"
