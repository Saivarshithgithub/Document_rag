#!/bin/bash
set -e

IMAGES=(
  "bitnami/kubectl:latest"
  "qdrant/qdrant:v1.11.3"
)

echo "Downloading images"

for IMAGE in "${IMAGES[@]}"; do
    echo "Processing: $IMAGE"
    docker pull $IMAGE
    minikube image load $IMAGE
    echo "Successfully loaded!"
done

echo "Cleaning up previous failed states..."
kubectl delete job qdrant-svc-api-key --ignore-not-found 2>/dev/null || true

echo "Images loaded"
