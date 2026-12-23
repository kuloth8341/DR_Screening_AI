import { state, resetActiveScreening } from "../state.js";
import { api } from "../api.js";
import {
  ICONS,
  escapeHtml,
  formatBytes,
  formatNumber,
  qualityBadgeHtml,
  showToast,
  withButtonLoading,
} from "../ui.js";

const MAX_SIZE_BYTES = 10 * 1024 * 1024;
const ALLOWED_EXT = /\.(jpe?g|png)$/i;
const ALLOWED_TYPES = ["image/jpeg", "image/png"];

function validateFile(file) {
  if (!file) return "Please select a retinal image file.";
  if (!ALLOWED_TYPES.includes(file.type) && !ALLOWED_EXT.test(file.name)) {
    return "Invalid file format. Only JPG, JPEG, and PNG retinal images are supported.";
  }
  if (file.size === 0) {
    return "The selected file is empty.";
  }
  if (file.size > MAX_SIZE_BYTES) {
    return `File size (${formatBytes(file.size)}) exceeds the 10 MB maximum limit.`;
  }
  return null;
}

export function renderNewScreening(container, { navigate, refreshHistory }) {
  const a = state.active;
  const previewSrc = a.localPreviewUrl || a.imageUrl || "";
  const qa = a.quality;
  const modelLoaded = Boolean(state.health && state.health.model_loaded);

  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>New Screening</h2>
          <p>Upload a retinal fundus image, verify technical image quality heuristics, and launch AI screening research analysis.</p>
        </div>
        <div class="page-header-actions">
          <button type="button" class="btn btn-secondary" id="nsResetBtn">Reset Session</button>
        </div>
      </div>

      ${
        !modelLoaded
          ? `<div class="alert alert-warning" role="status">
              ${ICONS.alert}
              <div>
                <strong>Model Checkpoint Not Loaded</strong>
                <div>You can still upload images and run automated quality assessments. AI Screening requires a trained checkpoint (<code>efficientnet_b0_dr.pth</code>).</div>
              </div>
            </div>`
          : ""
      }

      <div class="grid-2">
        <!-- Upload & Metadata -->
        <article class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">1. Retinal Image Upload</h3>
              <p class="card-subtitle">JPG, JPEG, or PNG · Maximum 10 MB</p>
            </div>
            ${a.screeningId ? `<span class="badge badge-info">Screening #${a.screeningId}</span>` : `<span class="badge badge-neutral">Not Uploaded</span>`}
          </div>
          <div class="card-body stack-md">
            <div
              class="dropzone"
              id="nsDropzone"
              tabindex="0"
              role="button"
              aria-label="Upload retinal fundus image. Press Enter or Space to browse, or drag and drop a JPG, JPEG, or PNG file."
            >
              <div class="dropzone-icon">${ICONS.upload}</div>
              <p><strong>Drag &amp; drop</strong> a fundus image here, or click to browse</p>
              <span class="dropzone-hint">Files are validated by extension, MIME type, and server-side Pillow integrity check</span>
              <input type="file" id="nsFileInput" accept=".jpg,.jpeg,.png,image/jpeg,image/png" class="sr-only">
            </div>

            <div id="nsFileInfo" class="${a.selectedFile || a.storedFilename ? "" : "hidden"}">
              <div class="mini-stats-grid">
                <div class="mini-stat">
                  <span>File</span>
                  <strong id="nsFileName" style="font-size:0.84rem;word-break:break-all;">${escapeHtml(a.selectedFile ? a.selectedFile.name : a.storedFilename || "--")}</strong>
                </div>
                <div class="mini-stat">
                  <span>Size</span>
                  <strong id="nsFileSize" style="font-size:0.84rem;">${a.selectedFile ? formatBytes(a.selectedFile.size) : formatBytes(a.fileSizeBytes)}</strong>
                </div>
              </div>
            </div>

            <div class="form-grid">
              <div class="form-group">
                <label class="form-label" for="nsPseudoId">Pseudonymous Participant ID (Optional)</label>
                <input
                  type="text"
                  id="nsPseudoId"
                  class="form-input"
                  maxlength="48"
                  placeholder="Auto-generated if blank (e.g. PT-RURAL01)"
                  value="${escapeHtml(a.patientPseudonymousId || "")}"
                >
              </div>
              <div class="form-group">
                <label class="form-label" for="nsRegionCode">Camp / Site Code (Optional)</label>
                <input
                  type="text"
                  id="nsRegionCode"
                  class="form-input"
                  maxlength="48"
                  placeholder="e.g. CAMP-MH-04"
                  value="${escapeHtml(a.regionCode || "")}"
                >
              </div>
            </div>
            <p class="form-hint">Privacy notice: Do not enter names, phone numbers, Aadhaar IDs, or personal medical details.</p>

            <div class="progress-wrap hidden" id="nsProgressWrap" aria-live="polite">
              <div class="progress-header">
                <span id="nsProgressLabel">Uploading image...</span>
                <strong id="nsProgressPct">0%</strong>
              </div>
              <div class="progress-track">
                <div class="progress-fill" id="nsProgressFill"></div>
              </div>
            </div>

            <div id="nsFeedback" class="hidden" role="alert"></div>

            <div class="action-row">
              <button type="button" class="btn btn-primary" id="nsUploadBtn" ${a.selectedFile && !a.screeningId ? "" : "disabled"}>
                ${ICONS.upload}
                <span>Upload Image</span>
              </button>
              <button type="button" class="btn btn-secondary" id="nsQualityBtn" ${a.screeningId ? "" : "disabled"}>
                ${ICONS.shield}
                <span>Run Quality Check</span>
              </button>
            </div>
          </div>
        </article>

        <!-- Preview & Quality Assessment -->
        <article class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">2. Preview &amp; Quality Assessment</h3>
              <p class="card-subtitle">Automated heuristics for dimensions, lighting, contrast, and blur</p>
            </div>
            <span id="nsQaBadge">${qa ? qualityBadgeHtml(qa.quality_status) : `<span class="badge badge-neutral">Awaiting Check</span>`}</span>
          </div>
          <div class="card-body stack-md">
            <div class="media-frame">
              <img id="nsPreviewImg" src="${escapeHtml(previewSrc)}" alt="Selected retinal fundus image preview" class="${previewSrc ? "" : "hidden"}">
              <div id="nsPreviewEmpty" class="media-empty ${previewSrc ? "hidden" : ""}">
                ${ICONS.image}
                <div>No retinal image selected yet</div>
              </div>
            </div>

            <div class="mini-stats-grid cols-4">
              <div class="mini-stat">
                <span>Dimensions</span>
                <strong id="nsQaDims">${qa && qa.measurements ? `${qa.measurements.width}&times;${qa.measurements.height}` : "--"}</strong>
              </div>
              <div class="mini-stat">
                <span>Brightness</span>
                <strong id="nsQaBright">${qa && qa.measurements ? formatNumber(qa.measurements.brightness_mean) : "--"}</strong>
              </div>
              <div class="mini-stat">
                <span>Contrast</span>
                <strong id="nsQaContrast">${qa && qa.measurements ? formatNumber(qa.measurements.contrast_std) : "--"}</strong>
              </div>
              <div class="mini-stat">
                <span>Blur Var</span>
                <strong id="nsQaBlur">${qa && qa.measurements ? formatNumber(qa.measurements.blur_laplacian_var) : "--"}</strong>
              </div>
            </div>

            <div class="chip-row" id="nsQaChecks">
              ${
                qa && qa.checks
                  ? Object.entries(qa.checks)
                      .map(([k, v]) => `<span class="badge ${v === "pass" ? "badge-success" : v === "borderline" ? "badge-warning" : "badge-danger"}">${escapeHtml(k)}: ${escapeHtml(v)}</span>`)
                      .join("")
                  : ""
              }
            </div>

            <div id="nsRecaptureBox" class="${qa ? "" : "hidden"}">
              ${
                qa
                  ? `<div class="alert ${qa.recapture_recommended ? "alert-warning" : "alert-success"}">
                      ${qa.recapture_recommended ? ICONS.alert : ICONS.check}
                      <div>
                        <strong>${qa.recapture_recommended ? "Recapture Recommended" : "Basic Quality Checks Passed"}</strong>
                        <div>${escapeHtml(qa.recapture_recommendation || "")}</div>
                      </div>
                    </div>`
                  : ""
              }
            </div>

            <label class="checkbox-row">
              <input type="checkbox" id="nsAllowPoorCheckbox">
              <span>Allow research inference even if quality check marks image as unsuitable</span>
            </label>

            <div class="action-row" style="justify-content:space-between;">
              <button type="button" class="btn btn-primary btn-lg" id="nsStartScreeningBtn" ${a.screeningId ? "" : "disabled"}>
                ${ICONS.activity}
                <span>Start Screening</span>
              </button>
              <a href="#ai-analysis" class="btn btn-ghost btn-sm ${a.screeningId ? "" : "hidden"}" id="nsSkipToAnalysis">
                Open AI Analysis ${ICONS.arrowRight}
              </a>
            </div>

            <p class="form-hint">
              Quality checks measure basic pixel statistics only and do not guarantee clinical diagnostic adequacy.
            </p>
          </div>
        </article>
      </div>
    </div>
  `;

  const dropzone = container.querySelector("#nsDropzone");
  const fileInput = container.querySelector("#nsFileInput");
  const uploadBtn = container.querySelector("#nsUploadBtn");
  const qualityBtn = container.querySelector("#nsQualityBtn");
  const startBtn = container.querySelector("#nsStartScreeningBtn");
  const resetBtn = container.querySelector("#nsResetBtn");
  const feedback = container.querySelector("#nsFeedback");
  const progressWrap = container.querySelector("#nsProgressWrap");
  const progressLabel = container.querySelector("#nsProgressLabel");
  const progressPct = container.querySelector("#nsProgressPct");
  const progressFill = container.querySelector("#nsProgressFill");

  function setFeedback(msg, kind = "info") {
    const icon = kind === "danger" ? ICONS.error : kind === "success" ? ICONS.check : kind === "warning" ? ICONS.alert : ICONS.info;
    feedback.className = `alert alert-${kind}`;
    feedback.innerHTML = `${icon}<div>${escapeHtml(msg)}</div>`;
    feedback.classList.remove("hidden");
  }

  function handleFile(file) {
    feedback.classList.add("hidden");
    const err = validateFile(file);
    if (err) {
      setFeedback(err, "danger");
      showToast(err, "error");
      return;
    }
    resetActiveScreening();
    state.active.selectedFile = file;
    state.active.localPreviewUrl = URL.createObjectURL(file);
    renderNewScreening(container, { navigate, refreshHistory });
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  });

  resetBtn.addEventListener("click", () => {
    resetActiveScreening();
    renderNewScreening(container, { navigate, refreshHistory });
  });

  uploadBtn.addEventListener("click", async () => {
    if (!state.active.selectedFile) return;
    const pseudoId = container.querySelector("#nsPseudoId").value;
    const regionCode = container.querySelector("#nsRegionCode").value;
    feedback.classList.add("hidden");
    progressWrap.classList.remove("hidden");
    progressLabel.textContent = "Uploading retinal image...";
    progressPct.textContent = "0%";
    progressFill.style.width = "0%";

    try {
      const res = await withButtonLoading(uploadBtn, "Uploading...", async () => {
        return api.uploadImage({
          file: state.active.selectedFile,
          patientPseudonymousId: pseudoId,
          regionCode,
          onProgress: (pct) => {
            progressPct.textContent = `${pct}%`;
            progressFill.style.width = `${pct}%`;
          },
        });
      });

      progressLabel.textContent = "Upload complete";
      state.active.screeningId = res.screening_id;
      state.active.screeningUid = res.screening_uid;
      state.active.patientPseudonymousId = res.patient_pseudonymous_id;
      state.active.regionCode = regionCode.trim() || null;
      state.active.storedFilename = res.stored_filename;
      state.active.imageUrl = res.image_url;
      state.active.width = res.width;
      state.active.height = res.height;
      state.active.fileSizeBytes = res.file_size_bytes;
      state.active.createdAt = res.created_at;
      state.active.selectedFile = null;

      if (state.prefs.autoQualityCheck) {
        try {
          progressLabel.textContent = "Running quality check...";
          const qa = await api.runQualityCheck(res.screening_id);
          state.active.quality = qa;
        } catch (qaErr) {
          showToast(`Uploaded, but quality check failed: ${qaErr.message}`, "warning");
        }
      }

      await refreshHistory();
      showToast(`Screening #${res.screening_id} uploaded securely.`, "success");
      renderNewScreening(container, { navigate, refreshHistory });
    } catch (err) {
      progressWrap.classList.add("hidden");
      setFeedback(err.message, "danger");
      showToast(err.message, "error");
    }
  });

  qualityBtn.addEventListener("click", async () => {
    if (!state.active.screeningId) return;
    feedback.classList.add("hidden");
    try {
      const qa = await withButtonLoading(qualityBtn, "Checking...", () =>
        api.runQualityCheck(state.active.screeningId)
      );
      state.active.quality = qa;
      await refreshHistory();
      showToast(`Quality check complete: ${qa.quality_status}.`, "success");
      renderNewScreening(container, { navigate, refreshHistory });
    } catch (err) {
      setFeedback(err.message, "danger");
      showToast(err.message, "error");
    }
  });

  startBtn.addEventListener("click", async () => {
    if (!state.active.screeningId) return;
    const allowPoor = container.querySelector("#nsAllowPoorCheckbox").checked;
    feedback.classList.add("hidden");

    if (!state.health || !state.health.model_loaded) {
      state.active.lastPredictError =
        (state.health && state.health.model_status_message) ||
        "Model not trained yet. Please train or load a valid checkpoint.";
      showToast(state.active.lastPredictError, "warning");
      navigate("ai-analysis");
      return;
    }

    try {
      const pred = await withButtonLoading(startBtn, "Analyzing...", () =>
        api.runPrediction(state.active.screeningId, allowPoor)
      );
      state.active.prediction = pred;
      state.active.lastPredictError = null;
      await refreshHistory();
      showToast("AI screening analysis completed.", "success");
      navigate("ai-analysis");
    } catch (err) {
      state.active.lastPredictError = err.message;
      setFeedback(err.message, "danger");
      showToast(err.message, "error");
    }
  });
}
