# 局域网摄像头检测

浏览器采集电脑摄像头的画面，通过同源 WSS 网关调用本机 TLS gRPC 服务。默认使用原版 YOLO26n 的 safetensors 模型检测人。页面显示带检测框的画面、人数、端到端延迟和检测帧率。

## 启动

从仓库根目录操作。需要 Poetry、Node.js、pnpm 和 OpenSSL。

```bash
poetry install --extras demo
pnpm --dir examples/demo01/web install --frozen-lockfile
pnpm --dir examples/demo01/web run build

demo_host=192.168.0.223
scripts/create_dev_certificates.sh "$demo_host"
poetry run python examples/demo01/serve.py --host "$demo_host"
```

将 `demo_host` 改为运行服务的局域网 IP。启动前准备好 `data-bin/models/yolo26n`，转换命令见[项目说明](../../README.md)。有可用 GPU 时可在启动命令后追加 `--device cuda:0`。服务默认使用 HTTPS 8443 和回环地址上的 gRPC 50051，可用 `--port` 和 `--grpc-port` 指定。

在摄像头电脑上导入 `data-bin/demo01/tls/ca.crt` 并信任其用于网站认证。Chrome 和 Edge 使用系统受信任根证书存储。然后打开 `https://<局域网 IP>:8443`，点击「启动摄像头」并允许访问。点击「停止摄像头」可释放访问权限。

证书 SAN 包含生成时指定的 IP 或域名以及 `localhost` 和 `127.0.0.1`。更换访问地址时，用新的目录生成证书并通过 `--tls` 选用。只复制 CA 的公开证书 `ca.crt` 到客户端。

## 验证

```bash
pnpm --dir examples/demo01/web run lint
curl --cacert data-bin/demo01/tls/ca.crt https://192.168.0.223:8443/api/ready
```

有 Chromium、FFmpeg 和街景样图时可复现模拟摄像头测试。浏览器测试固定本地证书的公开密钥，curl 通过开发 CA 验证完整证书链。

```bash
poetry install --extras demo --with test
mkdir -p outputs/demo01
ffmpeg -loop 1 -i data-bin/checkpoints/bus.jpg -t 2 \
  -vf 'scale=-2:480,pad=640:480:(ow-iw)/2:0' -r 15 -pix_fmt yuv420p outputs/demo01/camera.y4m
poetry run python examples/demo01/verify.py https://192.168.0.223:8443 \
  --certificate data-bin/demo01/tls/server.crt --video outputs/demo01/camera.y4m
```
