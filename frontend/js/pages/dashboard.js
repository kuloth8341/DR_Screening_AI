import { state, hydrateActiveFromDetail } from "../state.js";
import { api } from "../api.js";
import {
  ICONS,
  escapeHtml,
  formatDateTime,
  formatPercent,
  qualityBadgeHtml,
  classBadgeHtml,
  showToast,
} from "../ui.js";

export function renderDashboard(container, { navigate, refreshAll }) {
  const health = state.health;
  const modelLoaded = Boolean(health && health.model_loaded);
  const deviceLabel = health ? health.device.toUpperCase() : "--";
  const total = state.history.total || 0;
  const items = state.history.items || [];

  const assessed = items.filter((i) => i.quality_status);
  const acceptable = assessed.filter((i) => i.quality_status === "acceptable");
  const qualityRate =
    assessed.length > 0 ? `${Math.round((acceptable.length / assessed.length) * 100)}%` : "--";

  const analyzed = items.filter((i) => i.predicted_class !== null && i.predicted_class !== undefined).length;
  const recent = items.slice(0, 6);

  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>Dashboard</h2>
          <p>Operational overview of local retinal screening records, model readiness, and recent activity.</p>
        </div>
        <div class="page-header-actions">
          <button type="button" class="btn btn-secondary" id="dashRefreshBtn">
            ${ICONS.refresh}
            <span>Refresh Status</span>
          </button>
          <a href="#new-screening" class="btn btn-primary">
            ${ICONS.upload}
            <span>New Screening</span>
          </a>
        </div>
      </div>

      ${
        !state.apiOnline
          ? `<div class="alert alert-danger" role="alert">
              ${ICONS.error}
              <div>
                <strong>Backend API Offline</strong>
                <div>Could not connect to FastAPI at <code>/health</code>. Verify the server is running and click Refresh Status.</div>
              </div>
            </div>`
          : !modelLoaded
          ? `<div class="alert alert-warning" role="status">
              ${ICONS.alert}
              <div>
                <strong>Trained Model Unavailable</strong>
                <div>${escapeHtml(health.model_status_message)} Upload, quality assessment, and history storage remain active. AI predictions and Grad-CAM heatmaps are disabled until a valid checkpoint is loaded.</div>
              </div>
            </div>`
          : ""
      }

      <section class="grid-kpi" aria-label="Key system metrics">
        <article class="kpi-card">
          <div class="kpi-top">
            <span class="kpi-label">Total Screenings</span>
            <span class="kpi-icon">${ICONS.db}</span>
          </div>
          <strong class="kpi-value">${total}</strong>
          <span class="kpi-meta">${analyzed} analyzed · SQLite local store</span>
        </article>

        <article class="kpi-card">
          <div class="kpi-top">
            <span class="kpi-label">Model Status</span>
            <span class="kpi-icon ${modelLoaded ? "success" : "warn"}">${ICONS.cpu}</span>
          </div>
          <strong class="kpi-value compact">${modelLoaded ? "Ready" : "Not Trained"}</strong>
          <span class="kpi-meta">${escapeHtml(modelLoaded ? health.model_version : "No valid checkpoint")}</span>
        </article>

        <article class="kpi-card">
          <div class="kpi-top">
            <span class="kpi-label">Compute Device</span>
            <span class="kpi-icon">${ICONS.activity}</span>
          </div>
          <strong class="kpi-value compact">${escapeHtml(deviceLabel)}</strong>
          <span class="kpi-meta">${health ? (health.cuda_available ? "CUDA acceleration active" : "CPU fallback active") : "Checking runtime..."}</span>
        </article>

        <article class="kpi-card">
          <div class="kpi-top">
            <span class="kpi-label">Quality Pass Rate</span>
            <span class="kpi-icon ${assessed.length > 0 ? "success" : ""}">${ICONS.shield}</span>
          </div>
          <strong class="kpi-value">${qualityRate}</strong>
          <span class="kpi-meta">${assessed.length > 0 ? `${acceptable.length} of ${assessed.length} acceptable` : "No checks run yet"}</span>
        </article>
      </section>

      <div class="grid-asym">
        <article class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Recent Screening Activity</h3>
              <p class="card-subtitle">Latest pseudonymous records fetched from SQLite</p>
            </div>
            <a href="#history" class="btn btn-secondary btn-sm">View All</a>
          </div>
          <div class="card-body">
            ${
              state.history.error
                ? `<div class="alert alert-danger" role="alert">${ICONS.error}<div>Failed to load records: ${escapeHtml(state.history.error)}</div></div>`
                : recent.length === 0
                ? `<div class="empty-state">
                    ${ICONS.image}
                    <h3>No screening records yet</h3>
                    <p>Upload a retinal fundus image to start a quality check and track screening history locally.</p>
                    <a href="#new-screening" class="btn btn-primary btn-sm">Start New Screening</a>
                  </div>`
                : `<div class="activity-list">
                    ${recent
                      .map(
                        (item) => `
                        <div class="activity-item">
                          <div class="activity-main">
                            <div class="activity-title">#${item.screening_id} · ${escapeHtml(item.patient_pseudonymous_id)}</div>
                            <div class="activity-meta">${formatDateTime(item.created_at)} · ${item.width}&times;${item.height}px</div>
                          </div>
                          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:flex-end;">
                            ${qualityBadgeHtml(item.quality_status)}
                            ${
                              item.predicted_class !== null && item.predicted_class !== undefined
                                ? classBadgeHtml(item.predicted_class, item.predicted_label)
                                : `<span class="badge badge-neutral">Pending Analysis</span>`
                            }
                            ${
                              item.confidence !== null && item.confidence !== undefined
                                ? `<span style="font-size:0.78rem;color:var(--text-muted);font-variant-numeric:tabular-nums;">${formatPercent(item.confidence)}</span>`
                                : ""
                            }
                            <button type="button" class="btn btn-ghost btn-sm" data-open-id="${item.screening_id}" aria-label="Open screening ${item.screening_id}">
                              Open ${ICONS.arrowRight}
                            </button>
                          </div>
                        </div>`
                      )
                      .join("")}
                  </div>`
            }
          </div>
        </article>

        <div class="stack-md">
          <article class="card">
            <div class="card-header">
              <h3 class="card-title">Quick Navigation</h3>
            </div>
            <div class="card-body stack-sm">
              <a href="#new-screening" class="btn btn-primary" style="justify-content:space-between;">
                <span>Upload Retinal Image &amp; Check Quality</span>
                ${ICONS.arrowRight}
              </a>
              <a href="#ai-analysis" class="btn btn-secondary" style="justify-content:space-between;">
                <span>Review AI Analysis (5 DR Categories)</span>
                ${ICONS.arrowRight}
              </a>
              <a href="#explainable-ai" class="btn btn-secondary" style="justify-content:space-between;">
                <span>Inspect Grad-CAM &amp; Grad-CAM++</span>
                ${ICONS.arrowRight}
              </a>
              <a href="#model-performance" class="btn btn-secondary" style="justify-content:space-between;">
                <span>View Saved Model Metrics</span>
                ${ICONS.arrowRight}
              </a>
            </div>
          </article>

          <article class="card">
            <div class="card-header">
              <h3 class="card-title">System Integrity</h3>
            </div>
            <div class="card-body">
              <div class="kv-list">
                <div class="kv-row">
                  <span class="kv-key">Database Connection</span>
                  <span class="kv-val">${health && health.database_connected ? `<span class="badge badge-success">Connected</span>` : `<span class="badge badge-danger">Unavailable</span>`}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-key">Retention Policy</span>
                  <span class="kv-val">${health ? `${health.retention_days} days` : "--"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-key">Architecture</span>
                  <span class="kv-val"><code>${escapeHtml(state.modelInfo ? state.modelInfo.architecture : "efficientnet_b0")}</code></span>
                </div>
                <div class="kv-row">
                  <span class="kv-key">Storage Mode</span>
                  <span class="kv-val">Local-first · Pseudonymous</span>
                </div>
              </div>
            </div>
          </article>
        </div>
      </div>
    </div>
  `;

  container.querySelector("#dashRefreshBtn").addEventListener("click", async () => {
    await refreshAll();
    renderDashboard(container, { navigate, refreshAll });
    showToast("Dashboard status refreshed.", "info", 2200);
  });

  container.querySelectorAll("[data-open-id]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sid = Number(btn.getAttribute("data-open-id"));
      try {
        const detail = await api.getScreeningDetail(sid);
        hydrateActiveFromDetail(detail);
        navigate(detail.result ? "ai-analysis" : "new-screening");
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });
}
