"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import {
  FaceDetector,
  FilesetResolver,
  type Detection,
} from "@mediapipe/tasks-vision";

type FaceBox = {
  left: number;
  top: number;
  width: number;
  height: number;
};

export default function Home() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const detectorRef = useRef<FaceDetector | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const pausedRef = useRef(false);

  const [boxes, setBoxes] = useState<FaceBox[]>([]);
  const [status, setStatus] = useState<"loading" | "active" | "error">("loading");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<number | null>(null);
  const [frameSize, setFrameSize] = useState({ width: 0, height: 0 });
  const [copied, setCopied] = useState<"idle" | "copied" | "error">("idle");
  const [paused, setPaused] = useState(false);

  const drawBoxes = useCallback(
    (ctx: CanvasRenderingContext2D, detections: FaceBox[]) => {
      ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#22d3ee";
      ctx.fillStyle = "rgba(34, 211, 238, 0.15)";
      for (const box of detections) {
        ctx.beginPath();
        ctx.rect(box.left, box.top, box.width, box.height);
        ctx.fill();
        ctx.stroke();
      }
    },
    []
  );

  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        // 1. Request camera access
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;

        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        await video.play();

        // 2. Load MediaPipe Vision WASM + model
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        if (cancelled) return;

        const detector = await FaceDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          minDetectionConfidence: 0.5,
        });
        if (cancelled) {
          detector.close();
          return;
        }
        detectorRef.current = detector;
        setStatus("active");

        // 3. Start detection loop
        const loop = () => {
          if (cancelled) return;
          const v = videoRef.current;
          const canvas = canvasRef.current;
          const det = detectorRef.current;
          if (!v || !canvas || !det || v.readyState < 2) {
            rafRef.current = requestAnimationFrame(loop);
            return;
          }

          // Sync canvas size
          if (canvas.width !== v.videoWidth || canvas.height !== v.videoHeight) {
            canvas.width = v.videoWidth;
            canvas.height = v.videoHeight;
            setFrameSize({ width: v.videoWidth, height: v.videoHeight });
          }

          if (!pausedRef.current) {
            const result = det.detectForVideo(v, performance.now());
            const mapped: FaceBox[] = (result.detections ?? []).map(
              (d: Detection) => {
                const bb = d.boundingBox!;
                return {
                  left: bb.originX,
                  top: bb.originY,
                  width: bb.width,
                  height: bb.height,
                };
              }
            );
            setBoxes(mapped);
            setLastUpdated(Date.now());

            const ctx = canvas.getContext("2d");
            if (ctx) drawBoxes(ctx, mapped);
          }

          rafRef.current = requestAnimationFrame(loop);
        };
        rafRef.current = requestAnimationFrame(loop);
      } catch (err) {
        console.error("Initialization error:", err);
        if (!cancelled) {
          setStatus("error");
          setErrorMsg(
            err instanceof Error ? err.message : "Failed to initialize face detection"
          );
        }
      }
    }

    init();

    return () => {
      cancelled = true;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      detectorRef.current?.close();
    };
  }, [drawBoxes]);

  const formattedStatus =
    status === "active"
      ? "Detecting faces in real time"
      : status === "error"
        ? "Camera unavailable"
        : "Loading...";

  const normalizedBoxes = boxes.map((box) => {
    const hasFrame = frameSize.width > 0 && frameSize.height > 0;
    return {
      ...box,
      centerX: box.left + box.width / 2,
      centerY: box.top + box.height / 2,
      normalized: hasFrame
        ? {
            x: box.left / frameSize.width,
            y: box.top / frameSize.height,
            w: box.width / frameSize.width,
            h: box.height / frameSize.height,
          }
        : null,
    };
  });

  const handleCopy = async () => {
    const payload = normalizedBoxes.map((box, index) => ({
      id: index + 1,
      pixel: {
        x: Math.round(box.left),
        y: Math.round(box.top),
        w: Math.round(box.width),
        h: Math.round(box.height),
      },
      center: {
        x: Math.round(box.centerX),
        y: Math.round(box.centerY),
      },
      normalized: box.normalized
        ? {
            x: Number(box.normalized.x.toFixed(3)),
            y: Number(box.normalized.y.toFixed(3)),
            w: Number(box.normalized.w.toFixed(3)),
            h: Number(box.normalized.h.toFixed(3)),
          }
        : null,
    }));

    try {
      await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
      setCopied("copied");
      setTimeout(() => setCopied("idle"), 1500);
    } catch (err) {
      console.error("Copy failed", err);
      setCopied("error");
      setTimeout(() => setCopied("idle"), 1500);
    }
  };

  const handleResetOverlay = () => {
    setBoxes([]);
    const ctx = canvasRef.current?.getContext("2d");
    if (ctx) {
      ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    }
  };

  const togglePause = () => {
    const next = !pausedRef.current;
    pausedRef.current = next;
    setPaused(next);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-950 to-emerald-900 text-slate-50">
      <div className="mx-auto flex min-h-screen max-w-6xl flex-col gap-10 px-6 py-12 md:px-10">
        <header className="flex flex-col gap-3">
          <p className="text-sm uppercase tracking-[0.3em] text-emerald-300">
            Client-side vision
          </p>
          <h1 className="text-4xl font-semibold leading-tight md:text-5xl">
            Face coordinates straight from your browser
          </h1>
          <p className="max-w-2xl text-lg text-slate-200/80">
            Enable your camera to preview the stream and extract bounding boxes
            for every detected face. Processing runs entirely on the client via
            MediaPipe Vision—no video ever leaves the page.
          </p>
        </header>

        <main className="grid gap-6 lg:grid-cols-[2fr_1fr]">
          <section className="relative overflow-hidden rounded-2xl border border-white/10 bg-white/5 shadow-2xl shadow-emerald-900/30 backdrop-blur">
            <div className="relative aspect-video w-full">
              <video
                ref={videoRef}
                className="absolute inset-0 h-full w-full rounded-2xl object-cover"
                playsInline
                autoPlay
                muted
              />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full rounded-2xl"
              />
              <div className="absolute left-4 top-4 flex flex-wrap gap-3">
                <span className="rounded-full bg-black/50 px-3 py-1 text-sm font-medium text-emerald-100 ring-1 ring-emerald-300/40">
                  {formattedStatus}
                </span>
                <span className="rounded-full bg-black/30 px-3 py-1 text-sm font-medium text-emerald-100 ring-1 ring-white/10">
                  Faces: {boxes.length}
                </span>
                <span className="rounded-full bg-black/30 px-3 py-1 text-sm font-medium text-emerald-100 ring-1 ring-white/10">
                  Engine: MediaPipe Vision
                </span>
                {lastUpdated && (
                  <span className="rounded-full bg-black/30 px-3 py-1 text-sm font-medium text-emerald-100 ring-1 ring-white/10">
                    Updated {new Date(lastUpdated).toLocaleTimeString()}
                  </span>
                )}
              </div>
              {errorMsg && (
                <div className="absolute inset-0 flex items-center justify-center bg-slate-950/80 px-6 text-center text-sm font-medium text-rose-100">
                  {errorMsg}
                </div>
              )}
            </div>
          </section>

          <section className="flex flex-col gap-4 rounded-2xl border border-white/10 bg-slate-900/60 p-6 shadow-xl shadow-emerald-900/30">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm uppercase tracking-wide text-emerald-200/80">
                  Coordinate stream
                </p>
                <h2 className="text-xl font-semibold">Detected faces</h2>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={togglePause}
                  className="rounded-lg bg-emerald-400/15 px-3 py-1 text-xs font-semibold text-emerald-100 ring-1 ring-emerald-300/40 transition hover:bg-emerald-400/25"
                >
                  {paused ? "Resume" : "Pause"}
                </button>
                <button
                  type="button"
                  onClick={handleResetOverlay}
                  className="rounded-lg bg-white/10 px-3 py-1 text-xs font-semibold text-white ring-1 ring-white/10 transition hover:bg-white/20"
                >
                  Clear
                </button>
              </div>
            </div>
            <div className="grid gap-3 text-sm text-slate-200">
              {boxes.length === 0 ? (
                <p className="rounded-lg border border-dashed border-white/10 bg-white/5 px-4 py-3 text-slate-300">
                  No faces in frame yet. Center your face in the preview to see
                  pixel coordinates update.
                </p>
              ) : (
                normalizedBoxes.map((box, index) => (
                  <div
                    key={`${box.left}-${box.top}-${index}`}
                    className="rounded-lg border border-white/10 bg-white/5 px-4 py-3"
                  >
                    <p className="text-xs uppercase tracking-wide text-emerald-200/80">
                      Face {index + 1}
                    </p>
                    <div className="grid grid-cols-2 gap-1 font-mono text-xs text-slate-100 sm:text-sm">
                      <span>
                        x: {Math.round(box.left)}, y: {Math.round(box.top)}
                      </span>
                      <span>
                        w: {Math.round(box.width)}, h: {Math.round(box.height)}
                      </span>
                      <span>
                        cx: {Math.round(box.centerX)}, cy:{" "}
                        {Math.round(box.centerY)}
                      </span>
                      <span>
                        {box.normalized
                          ? `nx: ${box.normalized.x.toFixed(3)}, ny: ${box.normalized.y.toFixed(3)}`
                          : "nx: -, ny: -"}
                      </span>
                      <span>
                        {box.normalized
                          ? `nw: ${box.normalized.w.toFixed(3)}, nh: ${box.normalized.h.toFixed(3)}`
                          : "nw: -, nh: -"}
                      </span>
                    </div>
                  </div>
                ))
              )}
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleCopy}
                disabled={boxes.length === 0}
                className="rounded-lg bg-emerald-400/20 px-4 py-2 text-sm font-semibold text-emerald-50 ring-1 ring-emerald-300/50 transition hover:bg-emerald-400/30 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {copied === "copied"
                  ? "Copied JSON"
                  : copied === "error"
                    ? "Copy failed"
                    : "Copy coordinates"}
              </button>
              <span className="text-xs text-slate-300">
                {frameSize.width && frameSize.height
                  ? `Frame: ${frameSize.width}×${frameSize.height}px`
                  : "Frame size pending..."}
              </span>
            </div>
            <div className="rounded-lg border border-white/5 bg-black/20 px-4 py-3 text-xs text-slate-300">
              <p className="font-semibold text-emerald-100">How it works</p>
              <p className="mt-1 leading-relaxed">
                Uses MediaPipe Vision Tasks with the BlazeFace model running
                entirely in your browser via WebAssembly + GPU acceleration.
                Bounding boxes render on a canvas layered over the video, and
                coordinates update on every animation frame.
              </p>
            </div>
          </section>
        </main>
      </div>
    </div>
  );
}
