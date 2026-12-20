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

let detector = null;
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
    scoreThreshold: 0.35, // 切り分け用に少し下げて確認
    categoryAllowlist: ["person", "cat"],
  });
}

async function initDetector() {
  statusEl.textContent = "モデル読み込み中...";
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);

  try {
    detector = await createDetector(vision, "GPU");
    console.info("ObjectDetector initialized with GPU");
  } catch (gpuErr) {
    console.warn("GPU初期化失敗、CPUへフォールバック:", gpuErr);
    detector = await createDetector(vision, "CPU");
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
  lastVideoTime = -1;
  frameCount = 0;

  statusEl.textContent = "検知中";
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
      const detections = result.detections ?? [];
      let personCount = 0;
      let catCount = 0;

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      for (const det of detections) {
        const topCat = det.categories?.[0];
        const label = topCat?.categoryName;
        const score = topCat?.score ?? 0;
        const box = det.boundingBox;
        if (!box || (label !== "person" && label !== "cat")) continue;

        if (label === "person") personCount++;
        if (label === "cat") catCount++;

        const color = label === "cat" ? "#f59e0b" : "#22c55e";
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(box.originX, box.originY, box.width, box.height);
        drawLabel(`${label} ${(score * 100).toFixed(0)}%`, box, color);
      }

      statusEl.textContent = `人: ${personCount}人 / 猫: ${catCount}匹 (f:${frameCount})`;
    } catch (err) {
      console.error("detectForVideo error:", err);
      statusEl.textContent = `推論エラー: ${err.message}`;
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