#!/usr/bin/env bash
#
# bundle-images.sh
# Save every document-rag/* image built in this Docker daemon into ONE tar,
# compress with zstd, ready to drop into RKE2's /var/lib/rancher/rke2/agent/images/
#
set -euo pipefail

OUT_DIR="${OUT_DIR:-$(pwd)}"
OUT_NAME="${OUT_NAME:-document-rag-images}"
TAR="${OUT_DIR}/${OUT_NAME}.tar"
ZST="${TAR}.zst"

# Exact image refs that match values.yaml (image.repository:image.tag)
IMAGES=(
  document-rag/embedding-svc:latest
  document-rag/orchestrator-svc:latest
  document-rag/inference-svc:latest
  document-rag/classifier-svc:latest
  document-rag/openwebui:0.9.2
  document-rag/adapter:1.0.0
)

# Build info parallel to IMAGES (same order): "context_dir|extra_build_args"
BUILD_INFO=(
  "embedding-svc|"
  "orchestrator-svc|"
  "inference-svc|--build-arg OLLAMA_MODEL=qwen2.5:3b"
  "classifier-svc|--build-arg OLLAMA_MODEL=phi3"
  "frontend-svc/open-webui|"
  "frontend-svc/adapter|"
)

# Qdrant runs from a public image (not built locally) — include it too.
QDRANT_IMG="qdrant/qdrant:v1.11.3"
KUBECTL_IMG="bitnami/kubectl:latest"
REGISTRY_IMAGES=("$QDRANT_IMG" "$KUBECTL_IMG")

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "==> Verifying images are present in the local docker daemon..."
MISSING_IDX=()
MISSING_AF=()
for i in "${!IMAGES[@]}"; do
  img="${IMAGES[$i]}"
  if docker image inspect "$img" >/dev/null 2>&1; then
    echo "  found: $img"
  else
    echo "  MISSING: $img"
    MISSING_IDX+=("$i")
  fi
done
for img in "${REGISTRY_IMAGES[@]}"; do
  if docker image inspect "$img" >/dev/null 2>&1; then
    echo "  found: $img"
  else
    echo "  MISSING: $img"
    MISSING_AF+=("$img")
  fi
done

if [[ ${#MISSING_IDX[@]} -gt 0 || ${#MISSING_AF[@]} -gt 0 ]]; then
  echo ""
  echo "==> Missing: ${#MISSING_IDX[@]} document-rag image(s) + ${#MISSING_AF[@]} registry image(s)."
  if [[ ${#MISSING_IDX[@]} -gt 0 ]]; then
    echo "    Note: document-rag/inference-svc and document-rag/classifier-svc bake LLM models — each takes 10–20 min."
  fi
  read -r -p "Build/pull all missing images now? [y/N] " ans
  case "${ans,,}" in
    y|yes) ;;
    *) echo "Aborted."; exit 1 ;;
  esac

  # Pull registry base images first — some are used as build bases below.
  for img in "${MISSING_AF[@]}"; do
    echo ""
    echo "==> Pulling: $img"
    if ! docker pull "$img"; then
      echo "  Pull failed for $img. Check your network/registry access and re-run this script."
      exit 1
    fi
  done

  # Build document-rag/* images.
  for i in "${MISSING_IDX[@]}"; do
    img="${IMAGES[$i]}"
    IFS='|' read -r ctx args <<<"${BUILD_INFO[$i]}"
    echo ""
    echo "==> Building: $img  (context: $ctx ${args:+| args: $args})"
    if ! ( cd "$SCRIPT_DIR/$ctx" && eval docker build "$args" -t "$img" . ); then
      echo "  Build failed for $img. Fix the error above and re-run this script."
      exit 1
    fi
  done

  echo ""
  echo "==> All missing images built/pulled successfully."
fi

ALL_IMAGES=("${IMAGES[@]}" "${REGISTRY_IMAGES[@]}")

echo ""
SKIP_IMAGES=0
if [[ -s "$ZST" && "${FORCE:-0}" != "1" ]]; then
  echo "==> $ZST already exists ($(du -h "$ZST" | cut -f1)) — skipping image bundling."
  echo "    (FORCE=1 to rebuild from scratch.)"
  SKIP_IMAGES=1
fi

if [[ $SKIP_IMAGES -eq 0 ]] && [[ -s "$TAR" && "${FORCE:-0}" != "1" ]]; then
  echo "==> Reusing existing tar: $TAR ($(du -h "$TAR" | cut -f1))"
  echo "    (Skipping docker save. FORCE=1 to redo it.)"
elif [[ $SKIP_IMAGES -eq 0 ]]; then
  echo "==> Saving ${#ALL_IMAGES[@]} images into a single tar: $TAR"
  docker save -o "$TAR" "${ALL_IMAGES[@]}"
  echo "  tar size: $(du -h "$TAR" | cut -f1)"
fi

if [[ $SKIP_IMAGES -eq 0 ]]; then
echo ""
ZSTD_LEVEL="${ZSTD_LEVEL:-10}"
echo "==> Compressing with zstd (level $ZSTD_LEVEL, multithreaded)..."

# Auto-install zstd if missing (Debian/Ubuntu, RHEL/CentOS/Alma, Alpine, Arch).
ensure_zstd() {
  command -v zstd >/dev/null 2>&1 && return 0
  echo "  zstd not found — attempting install..."
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -qq && sudo apt-get install -y zstd
  elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y zstd
  elif command -v yum >/dev/null 2>&1; then
    sudo yum install -y zstd
  elif command -v apk >/dev/null 2>&1; then
    sudo apk add --no-cache zstd
  elif command -v pacman >/dev/null 2>&1; then
    sudo pacman -Sy --noconfirm zstd
  elif command -v brew >/dev/null 2>&1; then
    brew install zstd
  else
    echo "  ERROR: no supported package manager found. Install zstd manually."
    return 1
  fi
  command -v zstd >/dev/null 2>&1
}

if ! ensure_zstd; then
  exit 1
fi

zstd "-$ZSTD_LEVEL" -T0 --rm -f -o "$ZST" "$TAR"
echo "  final: $ZST  ($(du -h "$ZST" | cut -f1))"
fi

# ─── Package the umbrella Helm chart into a single self-contained .tgz ──────
echo ""
echo "==> Packaging the umbrella Helm chart..."

if ! command -v helm >/dev/null 2>&1; then
  echo "  helm not found. Install with one of:"
  echo "    curl https://baltocdn.com/helm/signing.asc | sudo apt-key add - && \\"
  echo "      sudo apt-get install apt-transport-https --yes && \\"
  echo "      echo 'deb https://baltocdn.com/helm/stable/debian/ all main' | sudo tee /etc/apt/sources.list.d/helm-stable-debian.list && \\"
  echo "      sudo apt-get update && sudo apt-get install -y helm"
  echo "    OR: curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash"
  exit 1
fi

CHART_DIR="$(cd "$(dirname "$0")" && pwd)/document-rag-deploy/helm"
if [[ ! -d "$CHART_DIR" ]]; then
  echo "  ERROR: chart directory not found at $CHART_DIR"
  exit 1
fi

echo "  Updating sub-chart dependencies (qdrant, embedding, inference, classifier, orchestrator, frontend)..."
helm dependency update "$CHART_DIR"

echo "  Packaging..."
helm package "$CHART_DIR" --destination "$OUT_DIR"
CHART_TGZ=$(ls -1t "$OUT_DIR"/document-rag-deploy-*.tgz | head -1)
echo "  final: $CHART_TGZ  ($(du -h "$CHART_TGZ" | cut -f1))"

echo ""
echo "==> Done. Two artifacts produced:"
echo "    1. $ZST           → ship to AlmaLinux (/var/lib/rancher/rke2/agent/images/)"
echo "    2. $CHART_TGZ     → ship to Windows client (anywhere)"

echo ""
echo "==> Done."
echo ""
echo "Next steps:"
echo "  1. scp $ZST  <user>@<alma-vm>:/tmp/"
echo "  2. ssh <user>@<alma-vm>"
echo "  3. sudo mkdir -p /var/lib/rancher/rke2/agent/images/"
echo "  4. sudo mv /tmp/${OUT_NAME}.tar.zst /var/lib/rancher/rke2/agent/images/"
echo "  5. sudo systemctl restart rke2-server     # or rke2-agent on worker nodes"
echo "  6. sudo /var/lib/rancher/rke2/bin/crictl images | grep document-rag   # verify import"
