import React, { useRef, useCallback, useEffect, useState } from "react";

/**
 * WebcamCapture — live webcam feed with frame capture capability.
 */
export default function WebcamCapture({ onFrame, isActive, interval = 300 }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const intervalRef = useRef(null);
  const [hasCamera, setHasCamera] = useState(true);

  // Start webcam
  useEffect(() => {
    let stream = null;

    async function startCamera() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, facingMode: "user" },
        });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
        setHasCamera(true);
      } catch (err) {
        console.error("Camera access denied:", err);
        setHasCamera(false);
      }
    }

    startCamera();

    return () => {
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  // Capture frames at the specified interval
  const captureFrame = useCallback(() => {
    if (!videoRef.current || !canvasRef.current || !onFrame) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const dataUrl = canvas.toDataURL("image/jpeg", 0.8);
    onFrame(dataUrl);
  }, [onFrame]);

  useEffect(() => {
    if (isActive) {
      intervalRef.current = setInterval(captureFrame, interval);
    } else {
      clearInterval(intervalRef.current);
    }

    return () => clearInterval(intervalRef.current);
  }, [isActive, interval, captureFrame]);

  if (!hasCamera) {
    return (
      <div className="webcam-error" role="alert">
        <p>Camera access is required for sign language detection.</p>
        <p>Please allow camera access and reload the page.</p>
      </div>
    );
  }

  return (
    <div className="webcam-container">
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        style={{ width: "100%", maxWidth: 640, borderRadius: 8 }}
        aria-label="Live webcam feed for sign language detection"
      />
      <canvas ref={canvasRef} style={{ display: "none" }} />
    </div>
  );
}
