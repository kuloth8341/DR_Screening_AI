import { state, savePrefs } from "../state.js";
import { ICONS, escapeHtml, showToast } from "../ui.js";

export function renderSettingsAbout(container, { refreshAll }) {
  const h = state.health;
  const m = state.modelInfo;
  const p = state.prefs;

  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>Settings &amp; About</h2>
          <p>Application metadata, model configuration, privacy preferences, data retention policy, and research limitations.</p>
        </div>
        <button type="button" class="btn btn-secondary" id="saRefreshBtn">
          ${ICONS.refresh}
          <span>Refresh Runtime Info</span>
        </button>
      </div>

      <div class="grid-2">
        <!-- Application Information -->
        <article class="card">
          <div class="card-header">
            <h3 class="card-title">Application Information</h3>
            <span class="badge ${state.apiOnline ? "badge-success" : "badge-danger"}">${state.apiOnline ? "API Online" : "API Offline"}</span>
          </div>
          <div class="card-body">
            <div class="kv-list">
              <div class="kv-row"><span class="kv-key">Platform</span><span class="kv-val">DR Screening AI (Rural India Research)</span></div>
              <div class="kv-row"><span class="kv-key">Frontend Architecture</span><span class="kv-val">Modular HTML / CSS / ES Modules</span></div>
              <div class="kv-row"><span class="kv-key">Backend API</span><span class="kv-val">FastAPI + SQLAlchemy (SQLite)</span></div>
              <div class="kv-row"><span class="kv-key">Database Status</span><span class="kv-val">${h && h.database_connected ? "Connected" : "Unavailable"}</span></div>
              <div class="kv-row"><span class="kv-key">Compute Device</span><span class="kv-val">${h ? `${escapeHtml(h.device.toUpperCase())} (CUDA: ${h.cuda_available})` : "--"}</span></div>
              <div class="kv-row"><span class="kv-key">Server Mode</span><span class="kv-val">Localhost only (no external uploads)</span></div>
            </div>
          </div>
        </article>

        <!-- Model Information -->
        <article class="card">
          <div class="card-header">
            <h3 class="card-title">Model Information</h3>
            <span class="badge ${m && m.model_loaded ? "badge-success" : "badge-warning"}">${m && m.model_loaded ? "Loaded" : "Not Trained"}</span>
          </div>
          <div class="card-body">
            <div class="kv-list">
              <div class="kv-row"><span class="kv-key">Architecture</span><span class="kv-val"><code>${escapeHtml(m ? m.architecture : "efficientnet_b0")}</code></span></div>
              <div class="kv-row"><span class="kv-key">Classes</span><span class="kv-val">${m ? m.num_classes : 5} (0 No DR – 4 Proliferative DR)</span></div>
              <div class="kv-row"><span class="kv-key">Input Resolution</span><span class="kv-val">${m ? `${m.input_size} × ${m.input_size} RGB` : "224 × 224 RGB"}</span></div>
              <div class="kv-row"><span class="kv-key">Model Version</span><span class="kv-val"><code>${escapeHtml(m ? m.model_version : "--")}</code></span></div>
              <div class="kv-row"><span class="kv-key">Checkpoint Path</span><span class="kv-val"><code>${escapeHtml(m ? m.checkpoint_path : "--")}</code></span></div>
              <div class="kv-row"><span class="kv-key">Status</span><span class="kv-val">${escapeHtml(m ? m.status_message : "Unavailable")}</span></div>
            </div>
          </div>
        </article>
      </div>

      <div class="grid-2">
        <!-- Privacy Settings -->
        <article class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Privacy &amp; Workflow Preferences</h3>
              <p class="card-subtitle">Saved locally in your browser (localStorage)</p>
            </div>
          </div>
          <div class="card-body">
            <div class="setting-row">
              <div>
                <div class="setting-title">Auto-run quality check after upload</div>
                <div class="setting-desc">Immediately evaluate brightness, contrast, focus, and resolution heuristics on upload.</div>
              </div>
              <label class="switch" aria-label="Toggle auto-run quality check">
                <input type="checkbox" id="prefAutoQa" ${p.autoQualityCheck ? "checked" : ""}>
                <span class="switch-slider"></span>
              </label>
            </div>

            <div class="setting-row">
              <div>
                <div class="setting-title">Confirm before deleting records</div>
                <div class="setting-desc">Show an explicit confirmation dialog before removing local images and database rows.</div>
              </div>
              <label class="switch" aria-label="Toggle delete confirmation">
                <input type="checkbox" id="prefConfirmDelete" ${p.confirmBeforeDelete ? "checked" : ""}>
                <span class="switch-slider"></span>
              </label>
            </div>

            <div class="setting-row">
              <div>
                <div class="setting-title">Pseudonymous-only mode reminder</div>
                <div class="setting-desc">Keep personal identifiers out of upload metadata. Never enter names or phone numbers.</div>
              </div>
              <label class="switch" aria-label="Toggle pseudonymous-only reminder">
                <input type="checkbox" id="prefPseudoOnly" ${p.requirePseudonymousOnly ? "checked" : ""}>
                <span class="switch-slider"></span>
              </label>
            </div>

            <div class="setting-row">
              <div>
                <div class="setting-title">Default explainability method</div>
                <div class="setting-desc">Preferred heatmap overlay option on the Explainable AI page.</div>
              </div>
              <select id="prefExplainMethod" class="form-select" style="width:auto;" aria-label="Default explainability method">
                <option value="gradcam++" ${p.preferredExplainMethod === "gradcam++" ? "selected" : ""}>Grad-CAM++</option>
                <option value="gradcam" ${p.preferredExplainMethod === "gradcam" ? "selected" : ""}>Grad-CAM</option>
              </select>
            </div>
          </div>
        </article>

        <!-- Data Retention Settings -->
        <article class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Data Retention Policy</h3>
              <p class="card-subtitle">Enforced server-side by FastAPI &amp; SQLite</p>
            </div>
            <span class="badge badge-info">${h ? `${h.retention_days} days` : "--"}</span>
          </div>
          <div class="card-body stack-md">
            <p style="font-size:0.87rem;color:var(--text-secondary);">
              The backend automatically purges screening records, uploaded retinal images, and generated Grad-CAM overlays older than the configured retention period whenever history is accessed.
            </p>
            <div class="kv-list">
              <div class="kv-row"><span class="kv-key">Active Server Retention</span><span class="kv-val"><strong>${h ? `${h.retention_days} days` : "--"}</strong></span></div>
              <div class="kv-row"><span class="kv-key">Configuration Variable</span><span class="kv-val"><code>DR_RETENTION_DAYS</code></span></div>
              <div class="kv-row"><span class="kv-key">Manual Deletion</span><span class="kv-val">Immediate via Screening History</span></div>
            </div>
            <pre class="code-block"><code># PowerShell example before starting the server
$env:DR_RETENTION_DAYS="30"
python app.py</code></pre>
          </div>
        </article>
      </div>

      <!-- Objectives & Limitations -->
      <div class="grid-2">
        <article class="card">
          <div class="card-header">
            <h3 class="card-title">Project Objectives</h3>
          </div>
          <div class="card-body">
            <ul class="clean-list">
              <li>Provide a reproducible, privacy-first research workflow for 5-grade diabetic retinopathy screening (0 No DR to 4 Proliferative DR).</li>
              <li>Enforce automated pre-screening image quality checks with recapture recommendations for outreach camera settings.</li>
              <li>Pair model probabilities with Grad-CAM and Grad-CAM++ visualizations to inspect relative model attention.</li>
              <li>Prevent silent inference on untrained or random weights by requiring a validated checkpoint.</li>
              <li>Keep all records pseudonymous, local-only, and deletable on demand.</li>
            </ul>
          </div>
        </article>

        <article class="card">
          <div class="card-header">
            <h3 class="card-title">Limitations &amp; Safeguards</h3>
          </div>
          <div class="card-body">
            <ul class="clean-list">
              <li><strong>Not a medical device:</strong> Cannot diagnose diabetic retinopathy, prescribe treatment, or replace an ophthalmologist.</li>
              <li><strong>Heuristic quality checks:</strong> Basic pixel statistics cannot detect all optical artifacts, field-of-view errors, or media opacities.</li>
              <li><strong>Explainability limits:</strong> Grad-CAM / Grad-CAM++ highlight model attention, not anatomical lesions or causal clinical evidence.</li>
              <li><strong>Dataset shift:</strong> Generalization depends heavily on training data diversity across portable fundus cameras and populations.</li>
            </ul>
          </div>
        </article>
      </div>
    </div>
  `;

  container.querySelector("#saRefreshBtn").addEventListener("click", async () => {
    await refreshAll();
    renderSettingsAbout(container, { refreshAll });
    showToast("Runtime information updated.", "info", 2200);
  });

  container.querySelector("#prefAutoQa").addEventListener("change", (e) => {
    savePrefs({ autoQualityCheck: e.target.checked });
    showToast("Preference saved.", "success", 1800);
  });
  container.querySelector("#prefConfirmDelete").addEventListener("change", (e) => {
    savePrefs({ confirmBeforeDelete: e.target.checked });
    showToast("Preference saved.", "success", 1800);
  });
  container.querySelector("#prefPseudoOnly").addEventListener("change", (e) => {
    savePrefs({ requirePseudonymousOnly: e.target.checked });
    showToast("Preference saved.", "success", 1800);
  });
  container.querySelector("#prefExplainMethod").addEventListener("change", (e) => {
    savePrefs({ preferredExplainMethod: e.target.value });
    showToast("Default explainability method updated.", "success", 1800);
  });
}
