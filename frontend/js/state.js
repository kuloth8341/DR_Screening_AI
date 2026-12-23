/**
 * Lightweight centralized client-side state store.
 * Never invents medical predictions or fabricated patient records.
 */

const PREFS_KEY = "dr_screening_ui_prefs_v1";

export const DR_CLASSES = [
  { id: 0, label: "No DR", short: "No DR", severity: "success" },
  { id: 1, label: "Mild DR", short: "Mild", severity: "info" },
  { id: 2, label: "Moderate DR", short: "Moderate", severity: "warning" },
  { id: 3, label: "Severe DR", short: "Severe", severity: "danger" },
  { id: 4, label: "Proliferative DR", short: "Proliferative", severity: "danger" },
];

const DEFAULT_PREFS = {
  autoQualityCheck: true,
  requirePseudonymousOnly: true,
  confirmBeforeDelete: true,
  preferredExplainMethod: "gradcam++",
  retentionNoticeDays: 90,
};

function loadPrefs() {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return { ...DEFAULT_PREFS };
    const parsed = JSON.parse(raw);
    return { ...DEFAULT_PREFS, ...parsed };
  } catch {
    return { ...DEFAULT_PREFS };
  }
}

export const state = {
  currentRoute: "dashboard",
  apiOnline: false,
  health: null,
  modelInfo: null,
  history: {
    total: 0,
    items: [],
    loaded: false,
    error: null,
  },
  // Currently selected or loaded screening session
  active: {
    screeningId: null,
    screeningUid: null,
    patientPseudonymousId: null,
    regionCode: null,
    storedFilename: null,
    imageUrl: null,
    localPreviewUrl: null,
    selectedFile: null,
    width: null,
    height: null,
    fileSizeBytes: null,
    createdAt: null,
    quality: null,
    prediction: null,
    lastPredictError: null,
    explain: {
      gradcam: null,
      "gradcam++": null,
    },
    lastExplainError: null,
  },
  prefs: loadPrefs(),
};

export function savePrefs(partial) {
  state.prefs = { ...state.prefs, ...partial };
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(state.prefs));
  } catch {
    // Ignore storage quota / privacy mode errors
  }
}

export function resetActiveScreening() {
  if (state.active.localPreviewUrl) {
    try {
      URL.revokeObjectURL(state.active.localPreviewUrl);
    } catch {
      // noop
    }
  }
  state.active = {
    screeningId: null,
    screeningUid: null,
    patientPseudonymousId: null,
    regionCode: null,
    storedFilename: null,
    imageUrl: null,
    localPreviewUrl: null,
    selectedFile: null,
    width: null,
    height: null,
    fileSizeBytes: null,
    createdAt: null,
    quality: null,
    prediction: null,
    lastPredictError: null,
    explain: {
      gradcam: null,
      "gradcam++": null,
    },
    lastExplainError: null,
  };
}

export function hydrateActiveFromDetail(detail) {
  resetActiveScreening();
  state.active.screeningId = detail.screening_id;
  state.active.screeningUid = detail.screening_uid;
  state.active.patientPseudonymousId = detail.patient_pseudonymous_id;
  state.active.regionCode = detail.region_code || null;
  state.active.storedFilename = detail.stored_filename;
  state.active.imageUrl = detail.image_url;
  state.active.width = detail.width;
  state.active.height = detail.height;
  state.active.fileSizeBytes = detail.file_size_bytes;
  state.active.createdAt = detail.created_at;

  if (detail.quality_assessment) {
    const qa = detail.quality_assessment;
    state.active.quality = {
      quality_status: qa.quality_status,
      measurements: {
        width: qa.width,
        height: qa.height,
        brightness_mean: qa.brightness_mean,
        contrast_std: qa.contrast_std,
        blur_laplacian_var: qa.blur_laplacian_var,
        ...(qa.details && qa.details.measurements ? qa.details.measurements : {}),
      },
      checks: (qa.details && qa.details.checks) || {},
      recapture_recommended: qa.recapture_recommended,
      recapture_recommendation: qa.recapture_reason || "",
      assessed_at: qa.assessed_at,
    };
  }

  if (detail.result) {
    state.active.prediction = {
      screening_id: detail.screening_id,
      screening_uid: detail.screening_uid,
      patient_pseudonymous_id: detail.patient_pseudonymous_id,
      predicted_class: detail.result.predicted_class,
      predicted_label: detail.result.predicted_label,
      confidence: detail.result.confidence,
      probabilities: detail.result.probabilities,
      quality_status: detail.quality_assessment
        ? detail.quality_assessment.quality_status
        : null,
      model_version: detail.result.model_version,
      cautious_summary: detail.result.cautious_summary,
      referral_guidance: detail.referral_record || null,
      created_at: detail.result.created_at,
    };

    if (detail.result.heatmap_overlay_url && detail.result.gradcam_method) {
      const m = detail.result.gradcam_method.toLowerCase();
      const key = m === "gradcam" ? "gradcam" : "gradcam++";
      state.active.explain[key] = {
        screening_id: detail.screening_id,
        method: key,
        target_class: detail.result.predicted_class,
        target_label: detail.result.predicted_label,
        original_image_url: detail.image_url,
        heatmap_overlay_url: detail.result.heatmap_overlay_url,
        side_by_side_url: detail.result.side_by_side_url,
        generated_at: detail.result.created_at,
      };
    }
  }
}
