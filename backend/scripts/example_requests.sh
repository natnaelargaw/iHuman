#!/usr/bin/env bash
# Example curl requests against the running service.
# Usage: ./scripts/example_requests.sh [BASE_URL]
BASE_URL="${1:-http://localhost:8000}"

echo "=== Human Presence Detection Service — example requests ==="
echo "Target: $BASE_URL"
echo ""

# ── Health check ──────────────────────────────────────────────────────────────
echo "--- GET /health ---"
curl -s "$BASE_URL/health" | python3 -m json.tool
echo ""

# ── Person detection — file upload ────────────────────────────────────────────
echo "--- POST /v1/detect/person (file upload) ---"
# Requires a test image. Create a minimal one with ImageMagick if available:
if command -v convert &>/dev/null; then
    convert -size 640x480 xc:white /tmp/test_image.jpg 2>/dev/null
fi
if [ -f /tmp/test_image.jpg ]; then
    curl -s -X POST "$BASE_URL/v1/detect/person" \
         -F "file=@/tmp/test_image.jpg;type=image/jpeg" | python3 -m json.tool
else
    echo "  (skipped — no test image at /tmp/test_image.jpg)"
fi
echo ""

# ── Person detection — URL ────────────────────────────────────────────────────
echo "--- POST /v1/detect/person/url ---"
curl -s -X POST "$BASE_URL/v1/detect/person/url" \
     -H "Content-Type: application/json" \
     -d '{"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"}' \
     | python3 -m json.tool
echo ""

# ── Promptable detection ──────────────────────────────────────────────────────
echo "--- POST /v1/detect/prompt (contains a person) ---"
if [ -f /tmp/test_image.jpg ]; then
    curl -s -X POST "$BASE_URL/v1/detect/prompt" \
         -F "file=@/tmp/test_image.jpg;type=image/jpeg" \
         -F "prompt=contains a person" | python3 -m json.tool
else
    echo "  (skipped — no test image)"
fi
echo ""

echo "--- POST /v1/detect/prompt (contains exposed skin) ---"
if [ -f /tmp/test_image.jpg ]; then
    curl -s -X POST "$BASE_URL/v1/detect/prompt" \
         -F "file=@/tmp/test_image.jpg;type=image/jpeg" \
         -F "prompt=contains exposed skin" | python3 -m json.tool
fi
echo ""

echo "=== Done ==="
