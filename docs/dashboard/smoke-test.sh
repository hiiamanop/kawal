#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-https://kawal.hiiamanop.my.id}"
CURL=(curl -sS -m 15)
if [ -n "${KAWAL_HOST_HEADER:-}" ]; then
  CURL+=(-H "Host: ${KAWAL_HOST_HEADER}")
fi

failures=0

fail() {
  echo "FAIL: $1"
  failures=$((failures + 1))
}

fetch() {
  "${CURL[@]}" -w $'\n%{http_code}' "$BASE_URL$1"
}

output=$(fetch "/up" || true)
if [ -n "$output" ]; then
  code=$(printf '%s' "$output" | tail -n 1)
  if [ "$code" = "200" ]; then
    echo "OK: health endpoint (/up)"
  else
    fail "health endpoint (/up) returned $code"
  fi
else
  fail "health endpoint (/up) is unreachable"
fi

output=$(fetch "/api/version" || true)
if [ -n "$output" ]; then
  code=$(printf '%s' "$output" | tail -n 1)
  body=$(printf '%s' "$output" | sed '$d')
  if [ "$code" = "200" ] && printf '%s' "$body" | grep -q '"laravel"'; then
    echo "OK: version endpoint (/api/version) -> $body"
  else
    fail "version endpoint returned $code or unexpected body"
  fi
else
  fail "version endpoint is unreachable"
fi

output=$(fetch "/cities/bandung" || true)
if [ -n "$output" ]; then
  code=$(printf '%s' "$output" | tail -n 1)
  body=$(printf '%s' "$output" | sed '$d')
  if [ "$code" = "200" ] && printf '%s' "$body" | grep -q 'CityBoard'; then
    echo "OK: Bandung board (/cities/bandung)"
  else
    fail "Bandung board returned $code or missing CityBoard data"
  fi
else
  fail "Bandung board is unreachable"
fi

output=$(fetch "/api/cities/bandung/dashboard" || true)
if [ -n "$output" ]; then
  code=$(printf '%s' "$output" | tail -n 1)
  body=$(printf '%s' "$output" | sed '$d')
  if [ "$code" = "200" ] && printf '%s' "$body" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["jurisdiction"]["slug"] == "bandung"; assert "total_tickets" in d["summary"]'; then
    echo "OK: Bandung dashboard API (/api/cities/bandung/dashboard)"
  else
    fail "Bandung dashboard API returned $code or unexpected JSON"
  fi
else
  fail "Bandung dashboard API is unreachable"
fi

if [ "$BASE_URL" = "https://kawal.hiiamanop.my.id" ] || [ "$BASE_URL" = "https://hiiamanop.my.id" ]; then
  telaah_code=$(curl -sS -m 15 -o /dev/null -w '%{http_code}' https://telaah.hiiamanop.my.id/api/health/live || true)
  if [ "$telaah_code" = "200" ]; then
    echo "OK: Telaah health remains 200"
  else
    fail "Telaah health returned $telaah_code"
  fi
fi

if [ "$failures" -gt 0 ]; then
  echo "SMOKE_FAILED: $failures check(s) failed"
  exit 1
fi

echo "SMOKE_OK"
