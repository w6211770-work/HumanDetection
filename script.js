import {
  PoseLandmarker,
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

let landmarker = null;
let activeDelegate = null;
let rafId = null;
let lastVideoTime = -1;
let frameCount = 0;

const FACING_MODE = "user"; // 内カメラ（背面は "environment"）
const IS_MIRROR = FACING_MODE === "user";

async function createLandmarker(vision, delegate) {
  return PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      delegate,
    },
    runningMode: "VIDEO",
    numPoses: 3, // 最大3人まで同時検知
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

async function initLandmarker() {
  statusEl.textContent = "モデル読み込み中...";
  const t0 = performance.now();
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
  console.info(`FilesetResolver OK (${Math.round(performance.now() - t0)}ms)`);

  try {
    landmarker = await createLandmarker(vision, "GPU");
    activeDelegate = "GPU";
    console.info("PoseLandmarker initialized with GPU");
  } catch (gpuErr) {
    console.warn("GPU初期化失敗、CPUへフォールバック:", gpuErr);
    landmarker = await createLandmarker(vision, "CPU");
    activeDelegate = "CPU";
    console.info("PoseLandmarker initialized with CPU");
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    statusEl.textContent = "このブラウザはカメラ非対応です";
    return;
  }

  if (!landmarker) {
    await initLandmarker();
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

function drawBoundingBoxFromLandmarks(landmarks, index) {
  let minX = 1,
    minY = 1,
    maxX = 0,
    maxY = 0;

  for (const lm of landmarks) {
    // 画面内にあるポイントのみ計算（見切れ対策）
    if (lm.visibility !== undefined && lm.visibility < 0.3) continue;
    if (lm.x < minX) minX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y > maxY) maxY = lm.y;
  }

  if (maxX <= minX || maxY <= minY) return;

  const x = Math.max(0, minX * canvas.width);
  const y = Math.max(0, minY * canvas.height);
  const w = Math.min(canvas.width - x, (maxX - minX) * canvas.width);
  const h = Math.min(canvas.height - y, (maxY - minY) * canvas.height);

  // 枠を描画
  ctx.strokeStyle = "#22c55e";
  ctx.lineWidth = 3;
  ctx.strokeRect(x, y, w, h);

  // 簡易的に関節点も描画（不要なら削除可）
  ctx.fillStyle = "#22c55e";
  for (const lm of landmarks) {
    if (lm.visibility !== undefined && lm.visibility < 0.5) continue;
    ctx.beginPath();
    ctx.arc(lm.x * canvas.width, lm.y * canvas.height, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // ラベル描画
  const text = `person #${index + 1}`;
  const textY = Math.max(20, y - 6);
  ctx.save();
  ctx.fillStyle = "#22c55e";
  ctx.font = "16px sans-serif";
  if (IS_MIRROR) {
    ctx.translate(x + w, textY);
    ctx.scale(-1, 1);
    ctx.fillText(text, 0, 0);
  } else {
    ctx.fillText(text, x, textY);
  }
  ctx.restore();
}

function detectLoop() {
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    frameCount++;

    try {
      const result = landmarker.detectForVideo(video, performance.now());
      const poses = result.landmarks ?? [];

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      poses.forEach((landmarks, i) => {
        drawBoundingBoxFromLandmarks(landmarks, i);
      });

      statusEl.textContent = `[${activeDelegate}] 人:${poses.length} f:${frameCount}`;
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
  landmarker?.close?.();
});