#!/usr/bin/env bash
set -euo pipefail
umask 077

host="${1:?Usage: create_dev_certificates.sh LAN_IP_OR_HOST [OUTPUT_DIR]}"
output="${2:-data-bin/demo01/tls}"
if [[ ! "$host" =~ ^[a-zA-Z0-9.:_-]+$ ]]; then
  printf 'Invalid certificate host: %s\n' "$host" >&2
  exit 1
fi
if [[ -e "$output" ]]; then
  printf 'Certificate directory already exists: %s\n' "$output" >&2
  exit 1
fi

parent="$(dirname "$output")"
mkdir -p "$parent"
work="$(mktemp -d "$parent/.yolo-tls.XXXXXXXX")"
trap 'rm -f "$work"/{ca.key,ca.crt,ca.srl,server.csr,server.key,server.crt,server.ext}; rmdir "$work" 2>/dev/null || true' EXIT

san="DNS:localhost,IP:127.0.0.1"
if [[ "$host" != localhost && "$host" != 127.0.0.1 ]]; then
  if [[ "$host" == *:* || "$host" =~ ^[0-9.]+$ ]]; then
    san+=",IP:$host"
  else
    san+=",DNS:$host"
  fi
fi

openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 365 -subj '/CN=YOLO-HF Development CA' \
  -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
  -addext 'keyUsage=critical,keyCertSign,cRLSign' \
  -keyout "$work/ca.key" -out "$work/ca.crt" 2>/dev/null
openssl req -new -newkey rsa:2048 -sha256 -nodes -subj "/CN=$host" \
  -keyout "$work/server.key" -out "$work/server.csr" 2>/dev/null
cat > "$work/server.ext" <<EXT
subjectAltName=$san
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
EXT
openssl x509 -req -sha256 -days 90 -CA "$work/ca.crt" -CAkey "$work/ca.key" -CAcreateserial \
  -in "$work/server.csr" -extfile "$work/server.ext" -out "$work/server.crt"
openssl verify -CAfile "$work/ca.crt" "$work/server.crt"
rm "$work/server.csr" "$work/server.ext" "$work/ca.srl"
chmod 644 "$work/ca.crt" "$work/server.crt"
mv -T "$work" "$output"
printf 'CA certificate: %s/ca.crt\n' "$output"
