#!/usr/bin/env bash
# Pull required Ollama models into the running 'ollama' container.
# Run once after `docker compose up -d`.
set -euo pipefail

CONTAINER="${CONTAINER:-rag-ollama}"
MODELS=("${PRIMARY_MODEL:-llama3.2}" "${FALLBACK_MODEL:-gemma3}" "${EMBED_MODEL:-nomic-embed-text}")

echo "Pulling models into container '$CONTAINER': ${MODELS[*]}"
for m in "${MODELS[@]}"; do
  echo "→ $m"
  docker exec "$CONTAINER" ollama pull "$m"
done
echo "Done."
