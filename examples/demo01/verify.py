"""用已知 JPEG 视频源验证摄像头权限、真实 WSS/gRPC 和释放逻辑。"""

import argparse
import base64
from pathlib import Path
import subprocess

from playwright.sync_api import sync_playwright


def leaf_key_pin(certificate: Path) -> str:
    pem = subprocess.check_output(["openssl", "x509", "-in", str(certificate), "-pubkey", "-noout"])
    der = subprocess.check_output(["openssl", "pkey", "-pubin", "-outform", "DER"], input=pem)
    sha = subprocess.check_output(["openssl", "dgst", "-sha256", "-binary"], input=der)
    return base64.b64encode(sha).decode("ascii")


def verify(url: str, certificate: Path, video: Path, output: Path, chromium: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as browser_api:
        browser = browser_api.chromium.launch(executable_path=chromium, args=[
            "--no-proxy-server",
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-video-capture={video.resolve()}",
            f"--ignore-certificate-errors-spki-list={leaf_key_pin(certificate)}",
        ])
        desktop = browser.new_page(viewport={"width": 1440, "height": 900})
        desktop.add_init_script("""
            const getMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            navigator.mediaDevices.getUserMedia = async (constraints) => {
                const stream = await getMedia(constraints);
                window.testTrack = stream.getVideoTracks()[0];
                return stream;
            };
        """)
        desktop.goto(url)
        assert desktop.evaluate("isSecureContext")
        desktop.screenshot(path=output / "desktop-idle.png")
        desktop.get_by_role("button", name="启动摄像头").click()
        desktop.wait_for_function("Number(document.querySelector('canvas').dataset.frameId) >= 5")
        assert desktop.get_by_role("status").text_content() == "检测中"
        assert int(desktop.get_by_test_id("person-count").text_content().split()[0]) > 0
        assert desktop.get_by_test_id("frame-size").text_content() != "—"
        desktop.screenshot(path=output / "desktop-live.png")
        desktop.get_by_role("button", name="停止摄像头").click()
        desktop.wait_for_function("window.testTrack?.readyState === 'ended'")
        assert desktop.get_by_role("status").text_content() == "未连接"
        assert desktop.locator("canvas").is_hidden()

        mobile = browser.new_page(viewport={"width": 390, "height": 844})
        mobile.add_init_script("""
            navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException('', 'NotAllowedError'));
        """)
        mobile.goto(url)
        assert mobile.evaluate("document.documentElement.scrollWidth === window.innerWidth")
        mobile.screenshot(path=output / "mobile-idle.png")
        mobile.get_by_role("button", name="启动摄像头").click()
        mobile.get_by_role("alert").wait_for()
        assert "摄像头访问被拒绝" in mobile.get_by_role("alert").text_content()
        mobile.get_by_role("button", name="重试摄像头").wait_for()
        mobile.screenshot(path=output / "mobile-permission.png")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo01"))
    parser.add_argument("--chromium", default="/usr/bin/chromium")
    verify(**vars(parser.parse_args()))
