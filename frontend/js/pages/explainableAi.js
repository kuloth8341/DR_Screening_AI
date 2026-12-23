import { DR_CLASSES, state } from "../state.js";
import { api } from "../api.js";
import {
  ICONS,
  escapeHtml,
  formatDateTime,
  showToast,
  withButtonLoading,
} from "../ui.js";

export function renderExplainableAi(container, { navigate, refreshHistory }) {
  const a = state.active;
  const modelLoaded = Boolean(state.health && state.health.model_loaded);
  const origSrc = a.imageUrl || a.localPreviewUrl || "";
  const cam = a.explain.gradcam;
  const camPP = a.explain["gradcam++"];
  const activeComparison = camPP || cam || null;

  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>Explainable AI</h2>
          <p>Compare the original retinal image with Grad-CAM and Grad-CAM++ model attention visualizations.</p>
        </div>
        <div class="page-header-actions">
          <select id="xaiTargetSelect" class="form-select" style="width:auto;" aria-label="Target DR category for explanation">
            <option value="">Predicted / Auto category</option>
            ${DR_CLASSES.map((c) => `<option value="${c.id}">${c.id} — ${escapeHtml(c.label)}</option>`).join("")}
          </select>
          <button type="button" class="btn btn-secondary" id="xaiGenGradCam" ${a.screeningId && modelLoaded ? "" : "disabled"}>
            Generate Grad-CAM
          </button>
          <button type="button" class="btn btn-primary" id="xaiGenGradCamPP" ${a.screeningId && modelLoaded ? "" : "disabled"}>
            Generate Grad-CAM++
          </button>
        </div>
      </div>

      <div class="alert alert-warning" role="note">
        ${ICONS.alert}
        <div>
          <strong>Important Limitation — Heatmaps Are Not Clinical Evidence</strong>
          <div>Grad-CAM and Grad-CAM++ visualize spatial regions in the final convolutional layer that influenced the neural network's score for a selected class. They are <strong>not</strong> anatomical lesion segmentation, medical proof, or causal clinical evidence.</div>
        </div>
      </div>

      ${
        !modelLoaded
          ? `<div class="alert alert-danger" role="alert">
              ${ICONS.error}
              <div>
                <strong>Explainability Unavailable — No Trained Model Loaded</strong>
                <div>${escapeHtml((state.health && state.health.model_status_message) || "Model not trained yet. Please train or load a valid checkpoint.")}</div>
              </div>
            </div>`
          : !a.screeningId
          ? `<div class="alert alert-info" role="status">
              ${ICONS.info}
              <div>No active screening selected. <a href="#new-screening">Upload a retinal image</a> or open one from <a href="#history">Screening History</a> to generate heatmaps.</div>
            </div>`
          : a.lastExplainError
          ? `<div class="alert alert-danger" role="alert">${ICONS.error}<div>${escapeHtml(a.lastExplainError)}</div></div>`
          : ""
      }

      <!-- Triple View: Original / Grad-CAM / Grad-CAM++ -->
      <div class="grid-3">
        <article class="card">
          <div class="card-header">
            <h3 class="card-title">Original Image</h3>
            <span class="badge badge-neutral">Input</span>
          </div>
          <div class="card-body">
            <div class="media-frame">
              <img src="${escapeHtml(origSrc)}" alt="Original retinal fundus image" class="${origSrc ? "" : "hidden"}">
              <div class="media-empty ${origSrc ? "hidden" : ""}">
                ${ICONS.image}
                <div>No image loaded</div>
              </div>
            </div>
            <p class="form-hint" style="margin-top:10px;">
              ${a.screeningId ? `Screening #${a.screeningId} · ${escapeHtml(a.patientPseudonymousId || "")}` : "Upload or load a screening record"}
            </p>
          </div>
        </article>

        <article class="card">
          <div class="card-header">
            <h3 class="card-title">Grad-CAM</h3>
            <span class="badge ${cam ? "badge-info" : "badge-neutral"}">${cam ? escapeHtml(cam.target_label) : "Not Generated"}</span>
          </div>
          <div class="card-body">
            <div class="media-frame">
              <img src="${cam ? `${escapeHtml(cam.heatmap_overlay_url)}?t=${Date.now()}` : ""}" alt="Grad-CAM heatmap overlay" class="${cam ? "" : "hidden"}">
              <div class="media-empty ${cam ? "hidden" : ""}">
                ${ICONS.eye}
                <div>${modelLoaded ? "Click Generate Grad-CAM" : "Requires trained checkpoint"}</div>
              </div>
            </div>
            <p class="form-hint" style="margin-top:10px;">
              ${cam ? `Generated ${formatDateTime(cam.generated_at)}` : "Global-average gradient weighting across feature maps."}
            </p>
          </div>
        </article>

        <article class="card">
          <div class="card-header">
            <h3 class="card-title">Grad-CAM++</h3>
            <span class="badge ${camPP ? "badge-info" : "badge-neutral"}">${camPP ? escapeHtml(camPP.target_label) : "Not Generated"}</span>
          </div>
          <div class="card-body">
            <div class="media-frame">
              <img src="${camPP ? `${escapeHtml(camPP.heatmap_overlay_url)}?t=${Date.now()}` : ""}" alt="Grad-CAM++ heatmap overlay" class="${camPP ? "" : "hidden"}">
              <div class="media-empty ${camPP ? "hidden" : ""}">
                ${ICONS.eye}
                <div>${modelLoaded ? "Click Generate Grad-CAM++" : "Requires trained checkpoint"}</div>
              </div>
            </div>
            <p class="form-hint" style="margin-top:10px;">
              ${camPP ? `Generated ${formatDateTime(camPP.generated_at)}` : "Higher-order pixel-wise weighting for multi-region focus."}
            </p>
          </div>
        </article>
      </div>

      <!-- Side-by-Side Comparison -->
      <article class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Side-by-Side Comparison</h3>
            <p class="card-subtitle">Interactive split comparison between the original retinal image and the generated heatmap overlay</p>
          </div>
          ${
            activeComparison && activeComparison.side_by_side_url
              ? `<a href="${escapeHtml(activeComparison.side_by_side_url)}?t=${Date.now()}" target="_blank" rel="noopener" class="btn btn-secondary btn-sm">Open Exported PNG</a>`
              : ""
          }
        </div>
        <div class="card-body">
          ${
            activeComparison && origSrc
              ? `<div class="grid-2" style="align-items:center;">
                  <div>
                    <div class="compare-stage" id="xaiCompareStage">
                      <img src="${escapeHtml(origSrc)}" alt="Original retinal image base layer">
                      <div class="compare-overlay-clip" id="xaiOverlayClip">
                        <img src="${escapeHtml(activeComparison.heatmap_overlay_url)}?t=${Date.now()}" alt="Heatmap overlay comparison layer">
                      </div>
                      <div class="compare-divider" id="xaiDivider"></div>
                    </div>
                    <div style="margin-top:12px;">
                      <label for="xaiSlider" class="form-label" style="display:flex;justify-content:space-between;">
                        <span>Original</span>
                        <span>Split: <strong id="xaiSliderVal">50%</strong> (${escapeHtml(activeComparison.method.toUpperCase())})</span>
                        <span>Heatmap</span>
                      </label>
                      <input type="range" id="xaiSlider" class="compare-range" min="0" max="100" value="50">
                    </div>
                  </div>
                  <div class="stack-sm">
                    <h4 style="font-size:0.95rem;color:var(--text-primary);">How to Read This Comparison</h4>
                    <ul class="clean-list">
                      <li>Warmer colors (yellow / red) indicate stronger relative convolutional activation for <strong>${escapeHtml(activeComparison.target_label)}</strong>.</li>
                      <li>Cooler regions (blue) contributed comparatively less to the network's output logit.</li>
                      <li>Because retinal cameras vary in illumination and focus, heatmaps can occasionally highlight image borders or artifacts.</li>
                      <li>Always consult a qualified ophthalmologist for clinical interpretation.</li>
                    </ul>
                  </div>
                </div>`
              : `<div class="empty-state">
                  ${ICONS.eye}
                  <h3>No comparison heatmap generated yet</h3>
                  <p>Once a trained model is loaded and a retinal image is selected, generate Grad-CAM or Grad-CAM++ to unlock the interactive side-by-side comparison.</p>
                </div>`
          }
        </div>
      </article>
    </div>
  `;

  async function triggerExplain(btn, method) {
    if (!state.active.screeningId) return;
    const targetVal = container.querySelector("#xaiTargetSelect").value;
    const targetClass = targetVal === "" ? null : Number(targetVal);
    try {
      const res = await withButtonLoading(btn, "Generating...", () =>
        api.runExplain(state.active.screeningId, method, targetClass)
      );
      state.active.explain[method] = res;
      state.active.lastExplainError = null;
      await refreshHistory();
      showToast(`${method.toUpperCase()} heatmap generated.`, "success");
      renderExplainableAi(container, { navigate, refreshHistory });
    } catch (err) {
      state.active.lastExplainError = err.message;
      showToast(err.message, "error");
      renderExplainableAi(container, { navigate, refreshHistory });
    }
  }

  const camBtn = container.querySelector("#xaiGenGradCam");
  const camPPBtn = container.querySelector("#xaiGenGradCamPP");
  if (camBtn) camBtn.addEventListener("click", () => triggerExplain(camBtn, "gradcam"));
  if (camPPBtn) camPPBtn.addEventListener("click", () => triggerExplain(camPPBtn, "gradcam++"));

  const slider = container.querySelector("#xaiSlider");
  const clip = container.querySelector("#xaiOverlayClip");
  const divider = container.querySelector("#xaiDivider");
  const valText = container.querySelector("#xaiSliderVal");
  if (slider && clip && divider) {
    slider.addEventListener("input", () => {
      const v = Number(slider.value);
      clip.style.clipPath = `inset(0 0 0 ${v}%)`;
      divider.style.left = `${v}%`;
      if (valText) valText.textContent = `${v}%`;
    });
  }
}
