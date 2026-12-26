import {
  ObjectDetector,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM_ROOT =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const startBtn = document.getElementById("startBtn");
const statusEl = document.getElementById("status");
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const logEl = document.getElementById("debugLog");
const logs = [];

function pushLog(level, args) {
  const msg = args
    .map((a) => {
      if (a instanceof Error) return `${a.name}: ${a.message}`;
      if (typeof a === "object" && a !== null) {
        try {
          return JSON.stringify(a);
        } catch {
          return String(a);
        }
      }
      return String(a);
    })
    .join(" ");
  const line = `[${new Date().toISOString().slice(11, 23)}] ${level}: ${msg}`;
  logs.push(line);
  if (logs.length > 80) logs.shift();
  if (logEl) logEl.textContent = logs.join("\n");
}

for (const level of ["info", "warn", "error"]) {
  const orig = console[level].bind(console);
  console[level] = (...args) => {
    try {
      orig(...args);
    } catch {
      // ignore
    }
    pushLog(level.toUpperCase(), args);
  };
}

window.addEventListener("error", (e) => {
  pushLog("UNCAUGHT", [e.message, `${e.filename}:${e.lineno}`]);
});
window.addEventListener("unhandledrejection", (e) => {
  pushLog("PROMISE", [e.reason]);
});

let detector = null;
let activeDelegate = null;
let rafId = null;
let lastVideoTime = -1;
let frameCount = 0;

const FACING_MODE = "user"; // 内カメラ（背面は "environment"）
const IS_MIRROR = FACING_MODE === "user";

async function createDetector(vision, delegate) {
  return ObjectDetector.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
      delegate,
    },
    runningMode: "VIDEO",
    scoreThreshold: 0.25, // 切り分け用に一旦下げる（普段は 0.4〜0.5 推奨）
    maxResults: 5,
  });
}

async function initDetector() {
  statusEl.textContent = "モデル読み込み中...";
  const t0 = performance.now();
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
  console.info(`FilesetResolver OK (${Math.round(performance.now() - t0)}ms)`);

  try {
    detector = await createDetector(vision, "GPU");
    activeDelegate = "GPU";
    console.info("ObjectDetector initialized with GPU");
  } catch (gpuErr) {
    console.warn("GPU初期化失敗、CPUへフォールバック:", gpuErr);
    detector = await createDetector(vision, "CPU");
    activeDelegate = "CPU";
    console.info("ObjectDetector initialized with CPU");
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    statusEl.textContent = "このブラウザはカメラ非対応です";
    return;
  }

  if (!detector) {
    await initDetector();
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: { ideal: FACING_MODE },
      width: { ideal: 640 },
      height: { ideal: 480 },
    },
    audio: false,
  });

  const mirrorTransform = IS_MIRROR ? "scaleX(-1)" : "none";
  video.style.transform = mirrorTransform;
  canvas.style.transform = mirrorTransform;

  video.srcObject = stream;

  await new Promise((resolve) => {
    if (video.readyState >= 1) return resolve();
    video.addEventListener("loadedmetadata", resolve, { once: true });
  });

  await video.play();

  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  console.info(`Video size: ${video.videoWidth}x${video.videoHeight}`);

  lastVideoTime = -1;
  frameCount = 0;

  statusEl.textContent = `検知中 (${activeDelegate})`;
  detectLoop();
}

function drawLabel(text, box, color) {
  const textX = box.originX;
  const textY = Math.max(20, box.originY - 6);

  ctx.save();
  ctx.fillStyle = color;
  ctx.font = "16px sans-serif";
  if (IS_MIRROR) {
    ctx.translate(textX + box.width, textY);
    ctx.scale(-1, 1);
    ctx.fillText(text, 0, 0);
  } else {
    ctx.fillText(text, textX, textY);
  }
  ctx.restore();
}

function detectLoop() {
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    frameCount++;

    try {
      const result = detector.detectForVideo(video, performance.now());
      const raw = result.detections ?? [];

      let personCount = 0;
      let catCount = 0;
      const topLabels = [];

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      for (const det of raw) {
        const topCat = det.categories?.[0];
        const label = topCat?.categoryName ?? "unknown";
        const score = topCat?.score ?? 0;
        const box = det.boundingBox;

        if (topLabels.length < 3) {
          topLabels.push(`${label}:${(score * 100).toFixed(0)}%`);
        }

        if (!box) continue;

        if (label === "person") personCount++;
        if (label === "cat") catCount++;

        const isTarget = label === "person" || label === "cat";
        const color =
          label === "cat" ? "#f59e0b" : label === "person" ? "#22c55e" : "#60a5fa";

        ctx.strokeStyle = color;
        ctx.lineWidth = isTarget ? 3 : 1;
        ctx.strokeRect(box.originX, box.originY, box.width, box.height);
        drawLabel(`${label} ${(score * 100).toFixed(0)}%`, box, color);
      }

      const labelText = topLabels.length ? topLabels.join(",") : "none";
      statusEl.textContent =
        `[${activeDelegate}] 人:${personCount} 猫:${catCount} raw:${raw.length} [${labelText}] f:${frameCount}`;
    } catch (err) {
      console.error("detectForVideo error:", err);
      statusEl.textContent = `推論エラー: ${err.message} f:${frameCount}`;
      return;
    }
  }
  rafId = requestAnimationFrame(detectLoop);
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    await startCamera();
  } catch (err) {
    console.error(err);
    statusEl.textContent = `エラー: ${err.message}`;
    startBtn.disabled = false;
  }
});

window.addEventListener("pagehide", () => {
  if (rafId) cancelAnimationFrame(rafId);
  const stream = video.srcObject;
  if (stream instanceof MediaStream) {
    stream.getTracks().forEach((t) => t.stop());
  }
  detector?.close?.();
});