import React, { useState, useCallback } from "react";
import WebcamCapture from "./components/WebcamCapture";
import PredictionDisplay from "./components/PredictionDisplay";
import PredictionHistory from "./components/PredictionHistory";
import { predictSign, resetSmoother, checkHealth } from "./services/api";
import "./App.css";

function App() {
  const [isDetecting, setIsDetecting] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [smoothedPrediction, setSmoothedPrediction] = useState(null);
  const [error, setError] = useState(null);
  const [historyRefresh, setHistoryRefresh] = useState(0);
  const [status, setStatus] = useState("idle"); // idle | detecting | error

  const handleFrame = useCallback(async (frameDataUrl) => {
    try {
      const result = await predictSign(frameDataUrl);
      setPrediction(result.prediction);
      setSmoothedPrediction(result.smoothed_prediction);
      setHistoryRefresh((prev) => prev + 1);
      setError(null);
      setStatus("detecting");
    } catch (err) {
      console.error("Prediction error:", err);
      setError("Failed to get prediction. Is the backend running?");
      setStatus("error");
    }
  }, []);

  const toggleDetection = async () => {
    if (!isDetecting) {
      // Check backend health first
      try {
        const health = await checkHealth();
        if (!health.model_loaded) {
          setError("Model not loaded on backend.");
          return;
        }
        setError(null);
      } catch {
        setError("Cannot connect to backend. Start it with: uvicorn backend.main:app --reload");
        return;
      }
    } else {
      setStatus("idle");
    }
    setIsDetecting(!isDetecting);
  };

  const handleReset = async () => {
    try {
      await resetSmoother();
      setPrediction(null);
      setSmoothedPrediction(null);
    } catch (err) {
      console.error("Reset error:", err);
    }
  };

  return (
    <div className="app">
      <header className="app-header">
        <h1>SignSense</h1>
        <p className="subtitle">Real-Time Sign Language Detection using Capsule Networks</p>
      </header>

      <main className="app-main">
        <div className="left-panel">
          <WebcamCapture
            onFrame={handleFrame}
            isActive={isDetecting}
            interval={400}
          />

          <div className="controls">
            <button
              onClick={toggleDetection}
              className={`btn-detect ${isDetecting ? "active" : ""}`}
              aria-label={isDetecting ? "Stop detection" : "Start detection"}
            >
              {isDetecting ? "Stop Detection" : "Start Detection"}
            </button>
            <button
              onClick={handleReset}
              className="btn-reset"
              aria-label="Reset prediction smoother"
            >
              Reset
            </button>
          </div>

          {error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}

          <div className="status-indicator">
            <span className={`status-dot ${status}`} />
            <span className="status-text">
              {status === "detecting" ? "Detecting..." : status === "error" ? "Error" : "Ready"}
            </span>
          </div>
        </div>

        <div className="right-panel">
          <PredictionDisplay
            prediction={prediction}
            smoothedPrediction={smoothedPrediction}
          />
          <PredictionHistory refreshTrigger={historyRefresh} />
        </div>
      </main>

      <footer className="app-footer">
        <p>SignSense — Capsule Network with Dynamic Routing (Sabour et al., 2017)</p>
      </footer>
    </div>
  );
}

export default App;
