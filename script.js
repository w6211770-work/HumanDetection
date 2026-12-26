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
    scoreThreshold: 0.4, // まずは 0.35〜0.5 に上げる
    maxResults: 5,
    categoryAllowlist: ["person", "cat"], // 必要なら外して比較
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
      const raw = result.detections ?? [];

      // ここに追加（約30フレームごとに確認）
      if (raw.length > 0 && frameCount % 30 === 0) {
        console.table(
          raw.map((d) => ({
            label: d.categories?.[0]?.categoryName,
            score: Number((d.categories?.[0]?.score ?? 0).toFixed(3)),
            w: Math.round(d.boundingBox?.width ?? 0),
            h: Math.round(d.boundingBox?.height ?? 0),
          }))
        );
      }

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
        `人:${personCount} 猫:${catCount} raw:${raw.length} [${labelText}] f:${frameCount}`;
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