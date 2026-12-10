export type Detection = { box: [number, number, number, number]; score: number; label: string };

type Ready = { type: "ready"; model: string };
type Frame = {
  type: "frame";
  frameId: number;
  width: number;
  height: number;
  processingMs: number;
  queueMs: number;
  detections: Detection[];
};
type Message = Ready | Frame | { type: "error"; message: string };

export type FrameMetrics = {
  count: number;
  latencyMs: number;
  fps: number | null;
  width: number;
  height: number;
};

const FRAME_INTERVAL = 100;
const FRAME_DEADLINE = 5000;
const MAX_CAPTURE_EDGE = 1280;

function errorMessage(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError") return "摄像头访问被拒绝。请在浏览器地址栏允许摄像头，然后重试。";
    if (error.name === "NotFoundError") return "未找到摄像头。连接摄像头后重试。";
    if (error.name === "NotReadableError") return "摄像头可能正被其他应用使用。释放摄像头后重试。";
  }
  return error instanceof Error ? error.message : "无法启动摄像头，请重试。";
}

export class CameraSession {
  private readonly capture = document.createElement("canvas");
  private readonly video = document.createElement("video");
  private readonly frames: number[] = [];
  private media: MediaStream | null = null;
  private socket: WebSocket | null = null;
  private timer: number | undefined;
  private deadline: number | undefined;
  private waiting: { id: number; captured: number } | null = null;
  private nextId = 1;
  private closed = false;

  constructor(
    private readonly preview: HTMLCanvasElement,
    private readonly onReady: (model: string) => void,
    private readonly onFrame: (metrics: FrameMetrics) => void,
    private readonly onError: (message: string) => void,
  ) {}

  async start() {
    try {
      if (!window.isSecureContext || !navigator.mediaDevices) {
        throw new Error("摄像头需要受信任的 HTTPS 连接。请检查证书后重试。");
      }
      const media = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
        audio: false,
      });
      if (this.closed) {
        for (const track of media.getTracks()) track.stop();
        return;
      }
      this.media = media;
      for (const track of media.getVideoTracks()) {
        track.addEventListener("ended", () => this.fail("摄像头已断开。重新连接后重试。"));
      }
      this.video.muted = true;
      this.video.playsInline = true;
      this.video.srcObject = media;
      await this.video.play();
      if (this.closed) return;

      this.socket = new WebSocket(`wss://${location.host}/ws`);
      this.deadline = window.setTimeout(() => this.fail("检测服务连接超时，请重试。"), FRAME_DEADLINE);
      this.socket.onmessage = (event) => this.receive(JSON.parse(event.data) as Message);
      this.socket.onerror = () => this.fail("无法连接检测服务，请重试。");
      this.socket.onclose = () => this.fail("检测连接已关闭，请重试。");
    } catch (error) {
      this.fail(errorMessage(error));
    }
  }

  stop() {
    this.closed = true;
    window.clearTimeout(this.timer);
    window.clearTimeout(this.deadline);
    this.socket?.close();
    this.video.pause();
    for (const track of this.media?.getTracks() ?? []) track.stop();
    this.video.srcObject = null;
    this.media = null;
    this.waiting = null;
  }

  private fail(message: string) {
    if (this.closed) return;
    this.stop();
    this.onError(message);
  }

  private captureFrame() {
    if (this.closed || this.socket?.readyState !== WebSocket.OPEN || this.waiting) return;
    const { videoWidth, videoHeight } = this.video;
    if (!videoWidth || !videoHeight) {
      this.timer = window.setTimeout(() => this.captureFrame(), FRAME_INTERVAL);
      return;
    }
    const scale = Math.min(1, MAX_CAPTURE_EDGE / Math.max(videoWidth, videoHeight));
    const width = Math.round(videoWidth * scale);
    const height = Math.round(videoHeight * scale);
    if (this.capture.width !== width) this.capture.width = width;
    if (this.capture.height !== height) this.capture.height = height;
    const canvas = this.capture.getContext("2d");
    if (!canvas) {
      this.fail("浏览器无法绘制摄像头画面。");
      return;
    }
    this.waiting = { id: this.nextId++, captured: performance.now() };
    canvas.drawImage(this.video, 0, 0, width, height);
    this.deadline = window.setTimeout(() => this.fail("检测帧处理超时，请重试。"), FRAME_DEADLINE);
    this.capture.toBlob((jpeg) => {
      if (this.closed || this.socket?.readyState !== WebSocket.OPEN) return;
      if (!jpeg) {
        this.fail("无法编码摄像头画面。");
        return;
      }
      this.socket.send(jpeg);
    }, "image/jpeg", 0.82);
  }

  private receive(message: Message) {
    if (this.closed) return;
    window.clearTimeout(this.deadline);
    if (message.type === "error") {
      this.fail(message.message);
      return;
    }
    if (message.type === "ready") {
      this.onReady(message.model);
      this.captureFrame();
      return;
    }
    if (this.waiting?.id !== message.frameId) {
      this.fail("检测结果与画面帧不匹配，请重新连接。");
      return;
    }

    const now = performance.now();
    const latencyMs = now - this.waiting.captured;
    this.waiting = null;
    this.draw(message);
    this.frames.push(now);
    while (this.frames.length > 2 && this.frames[1] < now - 1000) this.frames.shift();
    const elapsed = now - this.frames[0];
    this.onFrame({
      count: message.detections.length,
      latencyMs,
      fps: elapsed > 0 ? (1000 * (this.frames.length - 1)) / elapsed : null,
      width: message.width,
      height: message.height,
    });
    this.timer = window.setTimeout(() => this.captureFrame(), Math.max(0, FRAME_INTERVAL - latencyMs));
  }

  private draw(frame: Frame) {
    if (this.preview.width !== frame.width) this.preview.width = frame.width;
    if (this.preview.height !== frame.height) this.preview.height = frame.height;
    const canvas = this.preview.getContext("2d");
    if (!canvas) return;
    canvas.drawImage(this.capture, 0, 0);
    const colors = getComputedStyle(document.documentElement);
    const accent = colors.getPropertyValue("--accent");
    canvas.lineWidth = Math.max(frame.width / 320, 2);
    canvas.font = `${Math.max(frame.width / 52, 14)}px system-ui`;
    canvas.textBaseline = "middle";

    for (const detection of frame.detections) {
      const [left, top, right, bottom] = detection.box;
      canvas.strokeStyle = accent;
      canvas.strokeRect(left, top, right - left, bottom - top);
      const label = `${detection.label === "person" ? "人" : detection.label} ${Math.round(detection.score * 100)}%`;
      const textWidth = canvas.measureText(label).width + 12;
      const labelHeight = Math.max(frame.width / 30, 22);
      const labelTop = top >= labelHeight ? top - labelHeight : top;
      const labelLeft = Math.min(left, frame.width - textWidth);
      canvas.fillStyle = accent;
      canvas.fillRect(labelLeft, labelTop, textWidth, labelHeight);
      canvas.fillStyle = colors.getPropertyValue("--on-accent");
      canvas.fillText(label, labelLeft + 6, labelTop + labelHeight / 2);
    }
    this.preview.dataset.frameId = String(frame.frameId);
  }
}
