import { DR_CLASSES, state } from "../state.js";
import { api } from "../api.js";
import {
  ICONS,
  classBadgeHtml,
  escapeHtml,
  formatDateTime,
  formatPercent,
  qualityBadgeHtml,
  showToast,
  withButtonLoading,
} from "../ui.js";

function buildProbabilityMap(probabilities) {
  const map = {};
  if (Array.isArray(probabilities)) {
    probabilities.forEach((p) => {
      map[Number(p.class_id)] = Number(p.probability);
    });
  } else if (probabilities && typeof probabilities === "object") {
    DR_CLASSES.forEach((c) => {
      if (probabilities[c.label] !== undefined) {
        map[c.id] = Number(probabilities[c.label]);
      } else if (probabilities[String(c.id)] !== undefined) {
        map[c.id] = Number(probabilities[String(c.id)]);
      }
    });
  }
  return map;
}

export function renderAiAnalysis(container, { navigate, refreshHistory }) {
  const a = state.active;
  const imgSrc = a.imageUrl || a.localPreviewUrl || "";
  const modelLoaded = Boolean(state.health && state.health.model_loaded);
  const pred = modelLoaded || a.prediction ? a.prediction : null;
  const showUnavailable = !modelLoaded;
  const probMap = pred ? buildProbabilityMap(pred.probabilities) : {};

  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>AI Analysis</h2>
          <p>Review five-category diabetic retinopathy model outputs, confidence scores, and screening metadata.</p>
        </div>
        <div class="page-header-actions">
          <a href="#new-screening" class="btn btn-secondary">New Screening</a>
          <a href="#explainable-ai" class="btn btn-secondary">Explainable AI</a>
          <button type="button" class="btn btn-primary" id="aaRunBtn" ${a.screeningId && modelLoaded ? "" : "disabled"}>
            ${ICONS.activity}
            <span>Run AI Analysis</span>
          </button>
        </div>
      </div>

      ${
        showUnavailable
          ? `<div class="alert alert-danger" role="alert">
              ${ICONS.error}
              <div>
                <strong>Model Unavailable — Predictions Disabled</strong>
                <div>${escapeHtml(
                  (state.health && state.health.model_status_message) ||
                    "Model not trained yet. Please train or load a valid checkpoint."
                )} This interface strictly refuses to display fabricated or random-weight predictions.</div>
              </div>
            </div>`
          : a.lastPredictError
          ? `<div class="alert alert-danger" role="alert">
              ${ICONS.error}
              <div>
                <strong>Analysis Error</strong>
                <div>${escapeHtml(a.lastPredictError)}</div>
              </div>
            </div>`
          : ""
      }

      ${
        a.screeningId
          ? `<label class="checkbox-row">
              <input type="checkbox" id="aaAllowPoorCheckbox">
              <span>Allow research inference if quality assessment marked this image as unsuitable</span>
            </label>`
          : ""
      }

      <div class="grid-asym">
        <!-- Left: Probabilities & Summary -->
        <article class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Five-Category Model Output</h3>
              <p class="card-subtitle">Research categories 0 (No DR) through 4 (Proliferative DR)</p>
            </div>
            ${pred ? classBadgeHtml(pred.predicted_class, pred.predicted_label) : `<span class="badge badge-neutral">No Prediction</span>`}
          </div>
          <div class="card-body stack-md">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;padding:16px;background:var(--bg-input);border:1px solid var(--border-subtle);border-radius:var(--radius-md);">
              <div>
                <div style="font-size:0.74rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.05em;">Top Research Category</div>
                <div style="font-size:1.35rem;font-weight:700;color:var(--text-primary);margin-top:3px;">
                  ${pred ? `${escapeHtml(pred.predicted_class)} — ${escapeHtml(pred.predicted_label)}` : "Unavailable — Awaiting trained model"}
                </div>
              </div>
              <div style="text-align:right;">
                <div style="font-size:0.74rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.05em;">Confidence</div>
                <div style="font-size:1.65rem;font-weight:700;color:${pred ? "var(--cyan)" : "var(--text-dim)"};font-variant-numeric:tabular-nums;">
                  ${pred ? formatPercent(pred.confidence) : "--"}
                </div>
              </div>
            </div>

            <div class="prob-list" aria-label="Probability distribution across five DR categories">
              ${DR_CLASSES.map((c) => {
                const hasVal = pred && probMap[c.id] !== undefined && !Number.isNaN(probMap[c.id]);
                const pct = hasVal ? Math.max(0, Math.min(100, probMap[c.id] * 100)) : 0;
                const isTop = pred && Number(pred.predicted_class) === c.id;
                return `
                  <div class="prob-item ${isTop ? "is-top" : ""}">
                    <span class="prob-label">${c.id} · ${escapeHtml(c.label)}</span>
                    <div class="prob-track" role="progressbar" aria-valuenow="${hasVal ? pct.toFixed(1) : 0}" aria-valuemin="0" aria-valuemax="100" aria-label="${escapeHtml(c.label)} probability">
                      <div class="prob-fill" style="width:${hasVal ? pct.toFixed(1) : 0}%"></div>
                    </div>
                    <span class="prob-value">${hasVal ? `${pct.toFixed(1)}%` : "--"}</span>
                  </div>
                `;
              }).join("")}
            </div>

            ${
              pred
                ? `<div class="alert alert-info">
                    ${ICONS.info}
                    <div>
                      <strong>Cautious Research Summary</strong>
                      <div>${escapeHtml(pred.cautious_summary)}</div>
                    </div>
                  </div>`
                : `<p class="form-hint">No probability values are shown until a trained checkpoint performs inference on an uploaded retinal image.</p>`
            }

            ${
              pred && pred.referral_guidance
                ? `<div class="card" style="background:var(--bg-input);border-color:var(--border-default);">
                    <div class="card-body stack-sm" style="padding:14px 16px;">
                      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;">
                        <strong style="font-size:0.86rem;">Workflow Referral Guidance (Research Only)</strong>
                        <span class="badge ${pred.referral_guidance.priority_tier === "urgent_review" ? "badge-danger" : pred.referral_guidance.priority_tier === "priority" ? "badge-warning" : "badge-info"}">${escapeHtml(pred.referral_guidance.priority_tier)}</span>
                      </div>
                      <p style="font-size:0.83rem;color:var(--text-secondary);">${escapeHtml(pred.referral_guidance.guidance_note)}</p>
                      <span class="form-hint">Clinician approved: ${pred.referral_guidance.clinician_approved ? "Yes" : "No (requires qualified healthcare review)"}</span>
                    </div>
                  </div>`
                : ""
            }
          </div>
        </article>

        <!-- Right: Original Image & Metadata -->
        <div class="stack-md">
          <article class="card">
            <div class="card-header">
              <h3 class="card-title">Original Retinal Image</h3>
              ${a.quality ? qualityBadgeHtml(a.quality.quality_status) : `<span class="badge badge-neutral">Unchecked</span>`}
            </div>
            <div class="card-body">
              <div class="media-frame">
                <img src="${escapeHtml(imgSrc)}" alt="Original uploaded retinal fundus image" class="${imgSrc ? "" : "hidden"}">
                <div class="media-empty ${imgSrc ? "hidden" : ""}">
                  ${ICONS.image}
                  <div>No screening image loaded</div>
                  <div style="margin-top:10px;">
                    <a href="#new-screening" class="btn btn-secondary btn-sm">Upload Image</a>
                  </div>
                </div>
              </div>
            </div>
          </article>

          <article class="card">
            <div class="card-header">
              <h3 class="card-title">Screening Metadata</h3>
            </div>
            <div class="card-body">
              <div class="kv-list">
                <div class="kv-row">
                  <span class="kv-key">Screening Record</span>
                  <span class="kv-val">${a.screeningId ? `#${a.screeningId} (${escapeHtml(a.screeningUid || "")})` : "--"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-key">Participant ID (Pseudo)</span>
                  <span class="kv-val">${escapeHtml(a.patientPseudonymousId || "--")}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-key">Model Version</span>
                  <span class="kv-val"><code>${escapeHtml(pred ? pred.model_version : (state.health ? state.health.model_version : "--"))}</code></span>
                </div>
                <div class="kv-row">
                  <span class="kv-key">Screening Timestamp</span>
                  <span class="kv-val">${formatDateTime(pred ? pred.created_at : a.createdAt)}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-key">Image Quality</span>
                  <span class="kv-val">${a.quality ? escapeHtml(a.quality.quality_status) : "--"}</span>
                </div>
              </div>
            </div>
          </article>
        </div>
      </div>
    </div>
  `;

  const runBtn = container.querySelector("#aaRunBtn");
  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      if (!state.active.screeningId) {
        showToast("Upload or load a screening record first.", "warning");
        return;
      }
      const allowPoorEl = container.querySelector("#aaAllowPoorCheckbox");
      const allowPoor = allowPoorEl ? allowPoorEl.checked : false;
      try {
        const res = await withButtonLoading(runBtn, "Running...", () =>
          api.runPrediction(state.active.screeningId, allowPoor)
        );
        state.active.prediction = res;
        state.active.lastPredictError = null;
        await refreshHistory();
        showToast("AI analysis completed.", "success");
        renderAiAnalysis(container, { navigate, refreshHistory });
      } catch (err) {
        state.active.lastPredictError = err.message;
        showToast(err.message, "error");
        renderAiAnalysis(container, { navigate, refreshHistory });
      }
    });
  }
}
