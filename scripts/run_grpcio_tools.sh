#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python=(poetry run python)
version="$("${python[@]}" -c 'from importlib.metadata import version; print(version("grpcio"))')"
tools="$("${python[@]}" -c 'from importlib.metadata import version; print(version("grpcio-tools"))' 2>/dev/null || true)"
if [[ "$tools" != "$version" ]]; then
  "${python[@]}" -m pip install "grpcio-tools==$version"
fi
if ! "${python[@]}" -c 'from importlib.metadata import version; version("mypy-protobuf")' 2>/dev/null; then
  "${python[@]}" -m pip install 'mypy-protobuf==5.1.0'
fi
"${python[@]}" -m grpc_tools.protoc -I src --python_out=src --grpc_python_out=src \
  --mypy_out=src --mypy_grpc_out=src src/yolo_hf/proto/detection.proto
sed -i 's/[[:blank:]]*$//' src/yolo_hf/proto/detection_pb2_grpc.pyi
