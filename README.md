Face detection and live coordinate preview built with Next.js, TypeScript, and Tailwind CSS. The app runs entirely in the browser using the Face Detector API (Shape Detection), so video never leaves the page.

## Requirements

- Node.js 20.9+ (Next.js 16 will not start on older runtimes)
- Browser:
  - Chrome/Edge use the native Face Detector API.
  - Safari/Firefox automatically fall back to the MediaPipe face_detection WASM graph (downloads model from a CDN on first load).
  - MediaPipe model URL used: `https://cdn.jsdelivr.net/npm/@mediapipe/face_detection@0.4/face_detection_short_range.tflite`.

## Getting Started

```bash
npm install
npm run dev
# open http://localhost:3000
```

Allow camera access in the browser. Bounding boxes and pixel coordinates update in real time beside the preview.
