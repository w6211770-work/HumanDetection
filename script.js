
    import { ObjectDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest";

    const startBtn = document.getElementById("startBtn");
    const statusEl = document.getElementById("status");
    const video = document.getElementById("video");
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");

    let detector = null;
    let rafId = null;
    let lastVideoTime = -1;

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
          facingMode: { ideal: "environment" }, // インカメラなら "user"
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });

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
        const people = result.detections ?? [];
        statusEl.textContent = `検知人数: ${people.length}人`;

        for (const det of people) {
          const box = det.boundingBox;
          const score = det.categories?.[0]?.score ?? 0;
          if (!box) continue;

          ctx.strokeStyle = "#22c55e";
          ctx.lineWidth = 3;
          ctx.strokeRect(box.originX, box.originY, box.width, box.height);

          ctx.fillStyle = "#22c55e";
          ctx.font = "16px sans-serif";
          ctx.fillText(`person ${(score * 100).toFixed(0)}%`, box.originX, Math.max(20, box.originY - 6));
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
