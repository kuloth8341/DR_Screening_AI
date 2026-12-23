(() => {
  "use strict";

  const DR_CLASSES = [
    { id: 0, label: "No DR" },
    { id: 1, label: "Mild DR" },
    { id: 2, label: "Moderate DR" },
    { id: 3, label: "Severe DR" },
    { id: 4, label: "Proliferative DR" },
  ];

  const state = {
    selectedFile: null,
    currentScreeningId: null,
    currentImageUrl: null,
    modelLoaded: false,
  };

  const els = {
    sidebar: document.getElementById("sidebar"),
    mobileMenuBtn: document.getElementById("mobileMenuBtn"),
    navLinks: document.querySelectorAll(".nav-link"),
    headerModelPill: document.getElementById("headerModelPill"),
    headerDevicePill: document.getElementById("headerDevicePill"),
    kpiTotalScreenings: document.getElementById("kpiTotalScreenings"),
    kpiModelStatus: document.getElementById("kpiModelStatus"),
    kpiModelVersion: document.getElementById("kpiModelVersion"),
    kpiDevice: document.getElementById("kpiDevice"),
    kpiCudaStatus: document.getElementById("kpiCudaStatus"),
    kpiQualityRate: document.getElementById("kpiQualityRate"),
    untrainedModelBanner: document.getElementById("untrainedModelBanner"),
    untrainedModelText: document.getElementById("untrainedModelText"),
    refreshDashboardBtn: document.getElementById("refreshDashboardBtn"),

    dropzone: document.getElementById("dropzone"),
    imageFileInput: document.getElementById("imageFileInput"),
    patientPseudoInput: document.getElementById("patientPseudoInput"),
    regionCodeInput: document.getElementById("regionCodeInput"),
    uploadBtn: document.getElementById("uploadBtn"),
    runQualityBtn: document.getElementById("runQualityBtn"),
    clearSelectionBtn: document.getElementById("clearSelectionBtn"),
    uploadFeedback: document.getElementById("uploadFeedback"),

    retinalPreviewImg: document.getElementById("retinalPreviewImg"),
    previewPlaceholder: document.getElementById("previewPlaceholder"),
    qualityStatusBadge: document.getElementById("qualityStatusBadge"),
    qaDims: document.getElementById("qaDims"),
    qaBrightness: document.getElementById("qaBrightness"),
    qaContrast: document.getElementById("qaContrast"),
    qaBlur: document.getElementById("qaBlur"),
    qualityChecksRow: document.getElementById("qualityChecksRow"),
    recaptureBox: document.getElementById("recaptureBox"),
    recaptureTitle: document.getElementById("recaptureTitle"),
    recaptureText: document.getElementById("recaptureText"),

    allowPoorQualityCheckbox: document.getElementById("allowPoorQualityCheckbox"),
    runPredictBtn: document.getElementById("runPredictBtn"),
    resultCategoryBadge: document.getElementById("resultCategoryBadge"),
    predictedLabelText: document.getElementById("predictedLabelText"),
    predictedConfidenceText: document.getElementById("predictedConfidenceText"),
    resultModelVersion: document.getElementById("resultModelVersion"),
    resultTimestamp: document.getElementById("resultTimestamp"),
    resultQualityEcho: document.getElementById("resultQualityEcho"),
    cautiousSummaryText: document.getElementById("cautiousSummaryText"),
    probabilityBars: document.getElementById("probabilityBars"),
    referralBox: document.getElementById("referralBox"),
    referralPriorityBadge: document.getElementById("referralPriorityBadge"),
    referralGuidanceText: document.getElementById("referralGuidanceText"),
    predictFeedback: document.getElementById("predictFeedback"),

    gradcamMethodSelect: document.getElementById("gradcamMethodSelect"),
    runExplainBtn: document.getElementById("runExplainBtn"),
    explainOriginalImg: document.getElementById("explainOriginalImg"),
    explainOriginalEmpty: document.getElementById("explainOriginalEmpty"),
    explainHeatmapImg: document.getElementById("explainHeatmapImg"),
    explainHeatmapEmpty: document.getElementById("explainHeatmapEmpty"),
    downloadComparisonLink: document.getElementById("downloadComparisonLink"),
    explainFeedback: document.getElementById("explainFeedback"),

    refreshHistoryBtn: document.getElementById("refreshHistoryBtn"),
    historyTableBody: document.getElementById("historyTableBody"),

    infoArch: document.getElementById("infoArch"),
    infoInputSize: document.getElementById("infoInputSize"),
    infoCheckpointPath: document.getElementById("infoCheckpointPath"),
    infoModelLoaded: document.getElementById("infoModelLoaded"),
    infoDevice: document.getElementById("infoDevice"),
  };

  function showFeedback(el, message, type) {
    el.textContent = message;
    el.className = `inline-feedback ${type}`;
    el.classList.remove("hidden");
  }

  function hideFeedback(el) {
    el.classList.add("hidden");
    el.textContent = "";
  }

  function formatPercent(val) {
    if (val === null || val === undefined) return "--";
    return `${(Number(val) * 100).toFixed(1)}%`;
  }

  function formatDate(isoString) {
    if (!isoString) return "--";
    const dt = new Date(isoString);
    return Number.isNaN(dt.getTime()) ? isoString : dt.toLocaleString();
  }

  function badgeClassForQuality(status) {
    if (status === "acceptable" || status === "pass") return "badge badge-pass";
    if (status === "borderline") return "badge badge-warn";
    if (status === "unsuitable" || status === "fail") return "badge badge-fail";
    return "badge badge-neutral";
  }

  function renderEmptyProbabilityBars() {
    els.probabilityBars.innerHTML = DR_CLASSES.map(
      (c) => `
      <div class="prob-row">
        <span>${c.id} - ${c.label}</span>
        <div class="prob-track"><div class="prob-fill" style="width:0%"></div></div>
        <span>0.0%</span>
      </div>`
    ).join("");
  }

  function renderProbabilityBars(probListOrMap) {
    const map = {};
    if (Array.isArray(probListOrMap)) {
      probListOrMap.forEach((p) => {
        map[p.label] = p.probability;
      });
    } else if (probListOrMap && typeof probListOrMap === "object") {
      Object.assign(map, probListOrMap);
    }

    els.probabilityBars.innerHTML = DR_CLASSES.map((c) => {
      const prob = Number(map[c.label] || 0);
      const pct = Math.max(0, Math.min(100, prob * 100));
      return `
        <div class="prob-row">
          <span>${c.id} - ${c.label}</span>
          <div class="prob-track"><div class="prob-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span>${pct.toFixed(1)}%</span>
        </div>`;
    }).join("");
  }

  async function apiRequest(url, options = {}) {
    const resp = await fetch(url, options);
    let data = null;
    try {
      data = await resp.json();
    } catch {
      data = null;
    }
    if (!resp.ok) {
      const msg = (data && (data.detail || data.message)) || `Request failed (${resp.status})`;
      throw new Error(msg);
    }
    return data;
  }

  async function loadHealthAndModelInfo() {
    try {
      const [health, modelInfo] = await Promise.all([
        apiRequest("/health"),
        apiRequest("/api/model-info"),
      ]);

      state.modelLoaded = Boolean(health.model_loaded);
      els.headerDevicePill.textContent = `Device: ${health.device.toUpperCase()}`;
      els.kpiDevice.textContent = health.device.toUpperCase();
      els.kpiCudaStatus.textContent = health.cuda_available
        ? "NVIDIA CUDA available"
        : "CPU fallback active";

      if (health.model_loaded) {
        els.headerModelPill.textContent = `Model Ready (${health.model_version})`;
        els.headerModelPill.classList.remove("pill-warn");
        els.kpiModelStatus.textContent = "Trained & Loaded";
        els.kpiModelVersion.textContent = `Version: ${health.model_version}`;
        els.untrainedModelBanner.classList.add("hidden");
      } else {
        els.headerModelPill.textContent = "Model Not Trained";
        els.headerModelPill.classList.add("pill-warn");
        els.kpiModelStatus.textContent = "Not Trained";
        els.kpiModelVersion.textContent = "No valid checkpoint loaded";
        els.untrainedModelText.textContent = health.model_status_message;
        els.untrainedModelBanner.classList.remove("hidden");
      }

      els.infoArch.textContent = modelInfo.architecture;
      els.infoInputSize.textContent = `${modelInfo.input_size} x ${modelInfo.input_size} RGB`;
      els.infoCheckpointPath.textContent = modelInfo.checkpoint_path;
      els.infoModelLoaded.textContent = modelInfo.model_loaded
        ? `Yes (${modelInfo.model_version})`
        : modelInfo.status_message;
      els.infoDevice.textContent = `${modelInfo.device} (CUDA: ${modelInfo.cuda_available})`;
    } catch (err) {
      els.headerModelPill.textContent = "API Offline";
      els.headerModelPill.classList.add("pill-warn");
    }
  }

  async function loadHistory() {
    try {
      const data = await apiRequest("/api/history?limit=50");
      els.kpiTotalScreenings.textContent = String(data.total);

      const assessed = data.items.filter((i) => i.quality_status);
      const acceptable = assessed.filter((i) => i.quality_status === "acceptable");
      els.kpiQualityRate.textContent =
        assessed.length > 0
          ? `${Math.round((acceptable.length / assessed.length) * 100)}%`
          : "--";

      if (!data.items.length) {
        els.historyTableBody.innerHTML =
          '<tr><td colspan="8" class="empty-cell">No screening records stored yet.</td></tr>';
        return;
      }

      els.historyTableBody.innerHTML = data.items
        .map((item) => {
          const qaBadge = item.quality_status
            ? `<span class="${badgeClassForQuality(item.quality_status)}">${item.quality_status}</span>`
            : `<span class="badge badge-neutral">Pending</span>`;
          const predText =
            item.predicted_label !== null && item.predicted_label !== undefined
              ? `${item.predicted_class} - ${item.predicted_label}`
              : "--";
          const confText = item.confidence !== null ? formatPercent(item.confidence) : "--";
          const refText = item.referral_status || "--";
          return `
            <tr>
              <td>#${item.screening_id}</td>
              <td>${item.patient_pseudonymous_id}</td>
              <td>${qaBadge}</td>
              <td>${predText}</td>
              <td>${confText}</td>
              <td>${refText}</td>
              <td>${formatDate(item.created_at)}</td>
              <td>
                <button class="btn btn-secondary btn-sm" data-view-id="${item.screening_id}">Load</button>
                <button class="btn btn-danger btn-sm" data-delete-id="${item.screening_id}">Delete</button>
              </td>
            </tr>`;
        })
        .join("");
    } catch (err) {
      els.historyTableBody.innerHTML = `<tr><td colspan="8" class="empty-cell">Failed to load history: ${err.message}</td></tr>`;
    }
  }

  function resetQualityAndResultsUI() {
    els.qualityStatusBadge.textContent = "Awaiting Check";
    els.qualityStatusBadge.className = "badge badge-neutral";
    els.qaDims.textContent = "--";
    els.qaBrightness.textContent = "--";
    els.qaContrast.textContent = "--";
    els.qaBlur.textContent = "--";
    els.qualityChecksRow.innerHTML = "";
    els.recaptureBox.classList.add("hidden");

    els.resultCategoryBadge.textContent = "Not Run";
    els.resultCategoryBadge.className = "badge badge-neutral";
    els.predictedLabelText.textContent = "Awaiting screening";
    els.predictedConfidenceText.textContent = "--";
    els.resultModelVersion.textContent = "Model: --";
    els.resultTimestamp.textContent = "Timestamp: --";
    els.resultQualityEcho.textContent = "Quality: --";
    els.cautiousSummaryText.textContent =
      "Run AI screening once quality check passes and a trained checkpoint is loaded.";
    renderEmptyProbabilityBars();
    els.referralBox.classList.add("hidden");

    els.explainHeatmapImg.classList.add("hidden");
    els.explainHeatmapEmpty.classList.remove("hidden");
    els.downloadComparisonLink.classList.add("hidden");
    hideFeedback(els.predictFeedback);
    hideFeedback(els.explainFeedback);
  }

  function handleLocalFileSelect(file) {
    hideFeedback(els.uploadFeedback);
    if (!file) return;

    const validTypes = ["image/jpeg", "image/png"];
    const validExt = /\.(jpe?g|png)$/i.test(file.name);
    if (!validTypes.includes(file.type) && !validExt) {
      showFeedback(els.uploadFeedback, "Invalid file type. Select a JPG, JPEG, or PNG image.", "error");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      showFeedback(els.uploadFeedback, "File size exceeds the 10 MB limit.", "error");
      return;
    }

    state.selectedFile = file;
    state.currentScreeningId = null;
    els.uploadBtn.disabled = false;
    els.runQualityBtn.disabled = true;
    els.runPredictBtn.disabled = true;
    els.runExplainBtn.disabled = true;

    const reader = new FileReader();
    reader.onload = (ev) => {
      els.retinalPreviewImg.src = ev.target.result;
      els.retinalPreviewImg.classList.remove("hidden");
      els.previewPlaceholder.classList.add("hidden");
      els.explainOriginalImg.src = ev.target.result;
      els.explainOriginalImg.classList.remove("hidden");
      els.explainOriginalEmpty.classList.add("hidden");
    };
    reader.readAsDataURL(file);
    resetQualityAndResultsUI();
  }

  function applyQualityUI(qa) {
    els.qualityStatusBadge.textContent = qa.quality_status.toUpperCase();
    els.qualityStatusBadge.className = badgeClassForQuality(qa.quality_status);
    const m = qa.measurements || qa;
    els.qaDims.textContent = `${m.width} x ${m.height}`;
    els.qaBrightness.textContent = Number(m.brightness_mean).toFixed(1);
    els.qaContrast.textContent = Number(m.contrast_std).toFixed(1);
    els.qaBlur.textContent = Number(m.blur_laplacian_var).toFixed(1);

    const checks = qa.checks || (qa.details && qa.details.checks) || {};
    els.qualityChecksRow.innerHTML = Object.entries(checks)
      .map(
        ([key, val]) =>
          `<span class="${badgeClassForQuality(val)}">${key}: ${val}</span>`
      )
      .join("");

    els.recaptureBox.classList.remove("hidden");
    els.recaptureBox.classList.toggle("warn", Boolean(qa.recapture_recommended));
    els.recaptureTitle.textContent = qa.recapture_recommended
      ? "Recapture Recommended"
      : "Quality Heuristic Summary";
    els.recaptureText.textContent = qa.recapture_recommendation || qa.recapture_reason || "";
    els.resultQualityEcho.textContent = `Quality: ${qa.quality_status}`;
  }

  function applyPredictionUI(pred) {
    els.resultCategoryBadge.textContent = `Category ${pred.predicted_class}`;
    els.resultCategoryBadge.className =
      pred.predicted_class >= 3
        ? "badge badge-fail"
        : pred.predicted_class >= 1
        ? "badge badge-warn"
        : "badge badge-pass";
    els.predictedLabelText.textContent = `${pred.predicted_class} - ${pred.predicted_label}`;
    els.predictedConfidenceText.textContent = formatPercent(pred.confidence);
    els.resultModelVersion.textContent = `Model: ${pred.model_version}`;
    els.resultTimestamp.textContent = `Timestamp: ${formatDate(pred.created_at)}`;
    els.resultQualityEcho.textContent = `Quality: ${pred.quality_status || "--"}`;
    els.cautiousSummaryText.textContent = pred.cautious_summary;
    renderProbabilityBars(pred.probabilities);

    const ref = pred.referral_guidance || pred.referral_record;
    if (ref) {
      els.referralBox.classList.remove("hidden");
      els.referralPriorityBadge.textContent = ref.priority_tier;
      els.referralPriorityBadge.className =
        ref.priority_tier === "urgent_review"
          ? "badge badge-fail"
          : ref.priority_tier === "priority"
          ? "badge badge-warn"
          : "badge badge-info";
      els.referralGuidanceText.textContent = ref.guidance_note;
    }
  }

  function applyExplainUI(exp) {
    if (exp.original_image_url) {
      els.explainOriginalImg.src = exp.original_image_url;
      els.explainOriginalImg.classList.remove("hidden");
      els.explainOriginalEmpty.classList.add("hidden");
    }
    if (exp.heatmap_overlay_url) {
      els.explainHeatmapImg.src = `${exp.heatmap_overlay_url}?t=${Date.now()}`;
      els.explainHeatmapImg.classList.remove("hidden");
      els.explainHeatmapEmpty.classList.add("hidden");
    }
    if (exp.side_by_side_url) {
      els.downloadComparisonLink.href = `${exp.side_by_side_url}?t=${Date.now()}`;
      els.downloadComparisonLink.classList.remove("hidden");
    }
  }

  // Event wiring
  els.mobileMenuBtn.addEventListener("click", () => {
    els.sidebar.classList.toggle("open");
  });

  els.navLinks.forEach((link) => {
    link.addEventListener("click", () => {
      els.navLinks.forEach((l) => l.classList.remove("active"));
      link.classList.add("active");
      els.sidebar.classList.remove("open");
    });
  });

  els.dropzone.addEventListener("click", () => els.imageFileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.imageFileInput.click();
    }
  });
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => {
    els.dropzone.classList.remove("dragover");
  });
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleLocalFileSelect(e.dataTransfer.files[0]);
    }
  });

  els.imageFileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleLocalFileSelect(e.target.files[0]);
    }
  });

  els.clearSelectionBtn.addEventListener("click", () => {
    state.selectedFile = null;
    state.currentScreeningId = null;
    state.currentImageUrl = null;
    els.imageFileInput.value = "";
    els.uploadBtn.disabled = true;
    els.runQualityBtn.disabled = true;
    els.runPredictBtn.disabled = true;
    els.runExplainBtn.disabled = true;
    els.retinalPreviewImg.classList.add("hidden");
    els.previewPlaceholder.classList.remove("hidden");
    els.explainOriginalImg.classList.add("hidden");
    els.explainOriginalEmpty.classList.remove("hidden");
    hideFeedback(els.uploadFeedback);
    resetQualityAndResultsUI();
  });

  els.uploadBtn.addEventListener("click", async () => {
    if (!state.selectedFile) return;
    hideFeedback(els.uploadFeedback);
    els.uploadBtn.disabled = true;
    try {
      const formData = new FormData();
      formData.append("file", state.selectedFile);
      if (els.patientPseudoInput.value.trim()) {
        formData.append("patient_pseudonymous_id", els.patientPseudoInput.value.trim());
      }
      if (els.regionCodeInput.value.trim()) {
        formData.append("region_code", els.regionCodeInput.value.trim());
      }
      const res = await apiRequest("/api/upload", { method: "POST", body: formData });
      state.currentScreeningId = res.screening_id;
      state.currentImageUrl = res.image_url;
      els.retinalPreviewImg.src = res.image_url;
      els.explainOriginalImg.src = res.image_url;
      els.runQualityBtn.disabled = false;
      els.runPredictBtn.disabled = false;
      els.runExplainBtn.disabled = false;
      showFeedback(
        els.uploadFeedback,
        `Uploaded securely as ${res.stored_filename} (Screening #${res.screening_id}, ID: ${res.patient_pseudonymous_id}).`,
        "success"
      );
      await loadHistory();
    } catch (err) {
      showFeedback(els.uploadFeedback, err.message, "error");
      els.uploadBtn.disabled = false;
    }
  });

  els.runQualityBtn.addEventListener("click", async () => {
    if (!state.currentScreeningId) return;
    hideFeedback(els.uploadFeedback);
    try {
      const res = await apiRequest("/api/quality-check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ screening_id: state.currentScreeningId }),
      });
      applyQualityUI(res);
      showFeedback(els.uploadFeedback, `Quality assessment complete: ${res.quality_status}.`, "success");
      await loadHistory();
    } catch (err) {
      showFeedback(els.uploadFeedback, err.message, "error");
    }
  });

  els.runPredictBtn.addEventListener("click", async () => {
    if (!state.currentScreeningId) return;
    hideFeedback(els.predictFeedback);
    try {
      const res = await apiRequest("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          screening_id: state.currentScreeningId,
          allow_poor_quality: els.allowPoorQualityCheckbox.checked,
        }),
      });
      applyPredictionUI(res);
      showFeedback(els.predictFeedback, "Screening inference completed.", "success");
      await loadHistory();
    } catch (err) {
      showFeedback(els.predictFeedback, err.message, "error");
    }
  });

  els.runExplainBtn.addEventListener("click", async () => {
    if (!state.currentScreeningId) return;
    hideFeedback(els.explainFeedback);
    try {
      const res = await apiRequest("/api/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          screening_id: state.currentScreeningId,
          method: els.gradcamMethodSelect.value,
        }),
      });
      applyExplainUI(res);
      showFeedback(
        els.explainFeedback,
        `Generated ${res.method.toUpperCase()} attention map for '${res.target_label}'.`,
        "success"
      );
      await loadHistory();
    } catch (err) {
      showFeedback(els.explainFeedback, err.message, "error");
    }
  });

  els.historyTableBody.addEventListener("click", async (e) => {
    const viewBtn = e.target.closest("[data-view-id]");
    const delBtn = e.target.closest("[data-delete-id]");

    if (viewBtn) {
      const sid = Number(viewBtn.getAttribute("data-view-id"));
      try {
        const detail = await apiRequest(`/api/history/${sid}`);
        state.currentScreeningId = detail.screening_id;
        state.currentImageUrl = detail.image_url;
        els.retinalPreviewImg.src = detail.image_url;
        els.retinalPreviewImg.classList.remove("hidden");
        els.previewPlaceholder.classList.add("hidden");
        els.explainOriginalImg.src = detail.image_url;
        els.explainOriginalImg.classList.remove("hidden");
        els.explainOriginalEmpty.classList.add("hidden");
        els.runQualityBtn.disabled = false;
        els.runPredictBtn.disabled = false;
        els.runExplainBtn.disabled = false;
        resetQualityAndResultsUI();

        if (detail.quality_assessment) {
          applyQualityUI(detail.quality_assessment);
        }
        if (detail.result) {
          applyPredictionUI({
            ...detail.result,
            quality_status: detail.quality_assessment
              ? detail.quality_assessment.quality_status
              : null,
            referral_record: detail.referral_record,
          });
          applyExplainUI({
            original_image_url: detail.image_url,
            heatmap_overlay_url: detail.result.heatmap_overlay_url,
            side_by_side_url: detail.result.side_by_side_url,
          });
        }
        document.getElementById("screening-section").scrollIntoView({ behavior: "smooth" });
      } catch (err) {
        alert(`Could not load screening #${sid}: ${err.message}`);
      }
    }

    if (delBtn) {
      const sid = Number(delBtn.getAttribute("data-delete-id"));
      if (!confirm(`Delete screening #${sid} and its local image/Grad-CAM files?`)) return;
      try {
        await apiRequest(`/api/history/${sid}`, { method: "DELETE" });
        if (state.currentScreeningId === sid) {
          els.clearSelectionBtn.click();
        }
        await loadHistory();
      } catch (err) {
        alert(`Failed to delete screening #${sid}: ${err.message}`);
      }
    }
  });

  els.refreshDashboardBtn.addEventListener("click", async () => {
    await Promise.all([loadHealthAndModelInfo(), loadHistory()]);
  });
  els.refreshHistoryBtn.addEventListener("click", loadHistory);

  // Initialize
  renderEmptyProbabilityBars();
  loadHealthAndModelInfo();
  loadHistory();
})();
