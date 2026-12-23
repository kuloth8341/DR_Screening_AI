/**
 * Centralized API client connecting the frontend cleanly to FastAPI.
 * Uses fetch() for all JSON/REST endpoints and supports upload progress tracking.
 */

export class ApiError extends Error {
  constructor(message, status = 0, payload = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }
}

async function parseJsonSafe(response) {
  const contentType = response.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    return null;
  }
  try {
    return await response.json();
  } catch {
    return null;
  }
}

export async function apiFetch(url, options = {}) {
  let response;
  try {
    response = await fetch(url, {
      ...options,
      headers: {
        ...(options.headers || {}),
      },
    });
  } catch (networkErr) {
    throw new ApiError(
      "Unable to reach the screening API server. Ensure FastAPI is running on localhost:8000.",
      0,
      null
    );
  }

  const data = await parseJsonSafe(response);
  if (!response.ok) {
    const detail =
      (data && (data.detail || data.message)) ||
      `Server returned HTTP ${response.status} (${response.statusText || "Error"}).`;
    throw new ApiError(detail, response.status, data);
  }
  return data;
}

export const api = {
  getHealth() {
    return apiFetch("/health", { method: "GET" });
  },

  getModelInfo() {
    return apiFetch("/api/model-info", { method: "GET" });
  },

  /**
   * Upload retinal fundus image with live byte-level upload progress.
   * Uses XMLHttpRequest upload events (since fetch does not emit upload progress)
   * while falling back to identical ApiError semantics.
   */
  uploadImage({ file, patientPseudonymousId, regionCode, onProgress }) {
    const formData = new FormData();
    formData.append("file", file);
    if (patientPseudonymousId && patientPseudonymousId.trim()) {
      formData.append("patient_pseudonymous_id", patientPseudonymousId.trim());
    }
    if (regionCode && regionCode.trim()) {
      formData.append("region_code", regionCode.trim());
    }

    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/upload", true);

      xhr.upload.addEventListener("progress", (evt) => {
        if (evt.lengthComputable && typeof onProgress === "function") {
          const pct = Math.min(100, Math.round((evt.loaded / evt.total) * 100));
          onProgress(pct, evt.loaded, evt.total);
        }
      });

      xhr.addEventListener("load", () => {
        let data = null;
        try {
          data = JSON.parse(xhr.responseText || "null");
        } catch {
          data = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          if (typeof onProgress === "function") onProgress(100, file.size, file.size);
          resolve(data);
        } else {
          const detail =
            (data && (data.detail || data.message)) ||
            `Upload failed with HTTP ${xhr.status}.`;
          reject(new ApiError(detail, xhr.status, data));
        }
      });

      xhr.addEventListener("error", () => {
        reject(
          new ApiError(
            "Network error while uploading image. Check that the backend server is reachable.",
            0,
            null
          )
        );
      });

      xhr.addEventListener("abort", () => {
        reject(new ApiError("Image upload was cancelled.", 0, null));
      });

      xhr.send(formData);
    });
  },

  runQualityCheck(screeningId) {
    return apiFetch("/api/quality-check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ screening_id: Number(screeningId) }),
    });
  },

  runPrediction(screeningId, allowPoorQuality = false) {
    return apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        screening_id: Number(screeningId),
        allow_poor_quality: Boolean(allowPoorQuality),
      }),
    });
  },

  runExplain(screeningId, method = "gradcam++", targetClass = null) {
    const body = {
      screening_id: Number(screeningId),
      method,
    };
    if (targetClass !== null && targetClass !== undefined) {
      body.target_class = Number(targetClass);
    }
    return apiFetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },

  getHistory(limit = 200, offset = 0) {
    return apiFetch(`/api/history?limit=${encodeURIComponent(limit)}&offset=${encodeURIComponent(offset)}`, {
      method: "GET",
    });
  },

  getScreeningDetail(screeningId) {
    return apiFetch(`/api/history/${encodeURIComponent(screeningId)}`, {
      method: "GET",
    });
  },

  deleteScreening(screeningId) {
    return apiFetch(`/api/history/${encodeURIComponent(screeningId)}`, {
      method: "DELETE",
    });
  },

  /**
   * Fetch real saved evaluation metrics from outputs/. Returns null if absent.
   */
  async fetchSavedMetrics(url) {
    try {
      const response = await fetch(`${url}?t=${Date.now()}`, { method: "GET" });
      if (!response.ok) return null;
      return await response.json();
    } catch {
      return null;
    }
  },
};
