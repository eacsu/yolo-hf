import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { CameraSession, type FrameMetrics } from "./camera";
import "./tokens.css";
import "./style.css";

type State = "idle" | "connecting" | "live" | "error";

const statusLabels: Record<State, string> = {
  idle: "未连接",
  connecting: "正在连接",
  live: "检测中",
  error: "连接中断",
};

function CameraDemo() {
  const preview = useRef<HTMLCanvasElement>(null);
  const session = useRef<CameraSession | null>(null);
  const [state, setState] = useState<State>("idle");
  const [model, setModel] = useState("YOLO26n");
  const [metrics, setMetrics] = useState<FrameMetrics | null>(null);
  const [error, setError] = useState("");
  const running = state === "connecting" || state === "live";

  useEffect(() => {
    const controller = new AbortController();
    const stopOnExit = () => session.current?.stop();
    window.addEventListener("pagehide", stopOnExit);
    fetch("/api/ready", { signal: controller.signal })
      .then((response) => response.ok ? response.json() : null)
      .then((status: { model: string } | null) => {
        if (status) setModel(status.model.toLowerCase() === "yolo26n" ? "YOLO26n" : status.model);
      })
      .catch(() => { /* 连接时显示可操作的错误。 */ });
    return () => {
      controller.abort();
      stopOnExit();
      window.removeEventListener("pagehide", stopOnExit);
    };
  }, []);

  function toggleCamera() {
    if (running) {
      session.current?.stop();
      session.current = null;
      setMetrics(null);
      setState("idle");
      return;
    }
    if (!preview.current) return;
    setMetrics(null);
    setError("");
    setState("connecting");
    const camera = new CameraSession(
      preview.current,
      (modelName) => {
        setModel(modelName.toLowerCase() === "yolo26n" ? "YOLO26n" : modelName);
        setState("live");
      },
      setMetrics,
      (message) => {
        session.current = null;
        setError(message);
        setState("error");
      },
    );
    session.current = camera;
    void camera.start();
  }

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <span className="wordmark">YOLO-HF</span>
          <span className="theme-name">苍渊 · ABYSSUS</span>
        </div>
      </header>
      <main>
        <div className="heading">
          <h1>摄像头检测</h1>
          <button type="button" className={running ? "stop-button" : "start-button"} onClick={toggleCamera}>
            {running ? "停止摄像头" : state === "error" ? "重试摄像头" : "启动摄像头"}
          </button>
        </div>
        {error && <p className="error-message" role="alert">{error}</p>}
        <div className="workspace">
          <section className="monitor" aria-labelledby="preview-heading">
            <div className="monitor-header">
              <h2 id="preview-heading">画面预览</h2>
              <p className="stream-status" data-state={state} role="status">{statusLabels[state]}</p>
            </div>
            <div className="viewfinder">
              <canvas ref={preview} aria-label="带检测框的摄像头预览" hidden={!metrics || !running} />
              {(!metrics || !running) && (
                <div className="empty-view">
                  <div className="viewfinder-mark" aria-hidden="true"><i /><i /><i /><i /></div>
                  <span>{running ? "等待摄像头画面" : "摄像头未开启"}</span>
                </div>
              )}
            </div>
            <div className="monitor-footer">
              <span>摄像头</span>
              <span data-testid="frame-size">{metrics && running ? `${metrics.width} × ${metrics.height}` : "—"}</span>
            </div>
          </section>

          <aside className="readouts" aria-labelledby="readouts-heading">
            <div className="readouts-header">
              <h2 id="readouts-heading">实时检测</h2>
              <span className="model-name">{model}</span>
            </div>
            <dl>
              <div>
                <dt>检测人数</dt>
                <dd data-testid="person-count">{metrics && running ? metrics.count : "—"} <span>人</span></dd>
              </div>
              <div>
                <dt>端到端延迟</dt>
                <dd data-testid="latency">{metrics && running ? metrics.latencyMs.toFixed(1) : "—"} <span>ms</span></dd>
              </div>
              <div>
                <dt>检测帧率</dt>
                <dd data-testid="fps">{metrics?.fps != null && running ? metrics.fps.toFixed(1) : "—"} <span>FPS</span></dd>
              </div>
            </dl>
          </aside>
        </div>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<CameraDemo />);
