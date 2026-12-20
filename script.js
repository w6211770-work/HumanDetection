import { ObjectDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest";

const startBtn = document.getElementById("startBtn");
const statusEl = document.getElementById("status");
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let detector = null;
let rafId = null;
let lastVideoTime = -1;

const FACING_MODE = "user"; // 内カメラ（背面は "environment"）
const IS_MIRROR = FACING_MODE === "user";

async function initDetector() {
  statusEl.textContent = "モデル読み込み中...";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
  );
  detector = await ObjectDetector.createFromOptions(vision, {
    baseOptions: {
      // 汎用物体検出モデル（EfficientDet-Lite0系）の配置先をプロジェクトに合わせて指定
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    scoreThreshold: 0.5,
    categoryAllowlist: ["person"],
  });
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
      facingMode: { ideal: FACING_MODE }, // 内カメラ
      width: { ideal: 640 },
      height: { ideal: 480 },
    },
    audio: false,
  });

  // プレビューとCanvasを鏡像表示にする
  const mirrorTransform = IS_MIRROR ? "scaleX(-1)" : "none";
  video.style.transform = mirrorTransform;
  canvas.style.transform = mirrorTransform;

  video.srcObject = stream;
  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  statusEl.textContent = "検知中";
  detectLoop();
}

function detectLoop() {
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = detector.detectForVideo(video, performance.now());

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // detectLoop 内の集計・描画部分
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

      ctx.fillStyle = color;
      ctx.font = "16px sans-serif";
      ctx.fillText(
        `${label} ${(score * 100).toFixed(0)}%`,
        box.originX,
        Math.max(20, box.originY - 6)
      );
    }

statusEl.textContent = `人: ${personCount}人 / 猫: ${catCount}匹`;

    for (const det of people) {
      const box = det.boundingBox;
      const score = det.categories?.[0]?.score ?? 0;
      if (!box) continue;

      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 3;
      ctx.strokeRect(box.originX, box.originY, box.width, box.height);

      // canvas自体を scaleX(-1) にしているため、文字だけ反転を打ち消して描画
      const label = `person ${(score * 100).toFixed(0)}%`;
      const textX = box.originX;
      const textY = Math.max(20, box.originY - 6);

      ctx.save();
      ctx.fillStyle = "#22c55e";
      ctx.font = "16px sans-serif";
      if (IS_MIRROR) {
        ctx.translate(textX + box.width, textY);
        ctx.scale(-1, 1);
        ctx.fillText(label, 0, 0);
      } else {
        ctx.fillText(label, textX, textY);
      }
      ctx.restore();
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