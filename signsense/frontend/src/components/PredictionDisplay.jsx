import React from "react";

/**
 * PredictionDisplay — shows the current prediction, confidence score, and smoothed result.
 */
export default function PredictionDisplay({ prediction, smoothedPrediction }) {
  if (!prediction) {
    return (
      <div className="prediction-display" role="status" aria-live="polite">
        <h2>Prediction</h2>
        <p className="prediction-waiting">Waiting for detection...</p>
      </div>
    );
  }

  const { predicted_sign, confidence_score } = prediction;
  const confidencePercent = (confidence_score * 100).toFixed(1);

  const getConfidenceColor = (score) => {
    if (score >= 0.7) return "#22c55e";
    if (score >= 0.4) return "#eab308";
    return "#ef4444";
  };

  const confidenceColor = getConfidenceColor(confidence_score);

  return (
    <div className="prediction-display" role="status" aria-live="polite">
      <h2>Current Prediction</h2>

      <div className="prediction-sign" aria-label={`Predicted sign: ${predicted_sign}`}>
        <span className="sign-letter">{predicted_sign}</span>
      </div>

      {smoothedPrediction && smoothedPrediction !== predicted_sign && (
        <div className="smoothed-prediction">
          <span className="label">Smoothed: </span>
          <span className="sign-smoothed">{smoothedPrediction}</span>
        </div>
      )}

      <div className="confidence-section">
        <div className="confidence-label">
          Confidence: <strong style={{ color: confidenceColor }}>{confidencePercent}%</strong>
        </div>
        <div className="confidence-bar-bg" role="progressbar"
             aria-valuenow={confidencePercent} aria-valuemin="0" aria-valuemax="100">
          <div
            className="confidence-bar-fill"
            style={{
              width: `${confidencePercent}%`,
              backgroundColor: confidenceColor,
            }}
          />
        </div>
      </div>
    </div>
  );
}
