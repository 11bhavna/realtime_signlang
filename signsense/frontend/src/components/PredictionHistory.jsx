import React, { useState, useEffect, useCallback } from "react";
import { getPredictionHistory, clearHistory } from "../services/api";

/**
 * PredictionHistory — displays recent prediction results in a scrollable panel.
 */
export default function PredictionHistory({ refreshTrigger }) {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    try {
      const data = await getPredictionHistory(null, 30);
      setHistory(data.predictions || []);
    } catch (err) {
      console.error("Failed to fetch history:", err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory, refreshTrigger]);

  const handleClear = async () => {
    try {
      await clearHistory();
      setHistory([]);
    } catch (err) {
      console.error("Failed to clear history:", err);
    }
  };

  const formatTime = (timestamp) => {
    const date = new Date(timestamp);
    return date.toLocaleTimeString();
  };

  const getConfidenceClass = (score) => {
    if (score >= 0.7) return "high";
    if (score >= 0.4) return "medium";
    return "low";
  };

  return (
    <div className="history-panel" aria-label="Prediction history">
      <div className="history-header">
        <h2>Prediction History</h2>
        <button
          onClick={handleClear}
          className="btn-clear"
          aria-label="Clear prediction history"
          disabled={history.length === 0}
        >
          Clear
        </button>
      </div>

      {loading && <p className="history-loading">Loading...</p>}

      {!loading && history.length === 0 && (
        <p className="history-empty">No predictions yet. Start detecting to see history.</p>
      )}

      <div className="history-list" role="list">
        {history.map((item, index) => (
          <div key={item.id || index} className="history-item" role="listitem">
            <span className="history-sign">{item.predicted_sign}</span>
            <span className={`history-confidence ${getConfidenceClass(item.confidence_score)}`}>
              {(item.confidence_score * 100).toFixed(0)}%
            </span>
            <span className="history-time">{formatTime(item.timestamp)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
