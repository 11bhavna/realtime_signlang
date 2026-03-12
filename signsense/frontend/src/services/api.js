/**
 * API service for SignSense backend communication.
 */

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

/**
 * Send a webcam frame for sign language prediction.
 * @param {string} frameData - Base64-encoded image frame
 * @param {string|null} userId - Optional user ID
 * @returns {Promise<object>} Prediction response
 */
export async function predictSign(frameData, userId = null) {
  const response = await fetch(`${API_BASE}/api/predict/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      frame_data: frameData,
      user_id: userId,
    }),
  });

  if (!response.ok) {
    throw new Error(`Prediction failed: ${response.statusText}`);
  }

  return response.json();
}

/**
 * Reset the prediction smoother on the backend.
 */
export async function resetSmoother() {
  const response = await fetch(`${API_BASE}/api/predict/reset-smoother`, {
    method: "POST",
  });
  return response.json();
}

/**
 * Get prediction history.
 * @param {string|null} userId - Optional user ID filter
 * @param {number} limit - Max records to return
 */
export async function getPredictionHistory(userId = null, limit = 50) {
  const params = new URLSearchParams({ limit: limit.toString() });
  if (userId) params.append("user_id", userId);

  const response = await fetch(`${API_BASE}/api/history?${params}`);
  if (!response.ok) throw new Error("Failed to fetch history");
  return response.json();
}

/**
 * Clear prediction history.
 * @param {string|null} userId - Optional user ID
 */
export async function clearHistory(userId = null) {
  const params = userId ? `?user_id=${userId}` : "";
  const response = await fetch(`${API_BASE}/api/history${params}`, {
    method: "DELETE",
  });
  return response.json();
}

/**
 * Check API and model health.
 */
export async function checkHealth() {
  const response = await fetch(`${API_BASE}/api/health`);
  return response.json();
}

/**
 * Get statistics.
 */
export async function getStats() {
  const response = await fetch(`${API_BASE}/api/stats`);
  return response.json();
}
