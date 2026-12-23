import { state, hydrateActiveFromDetail, resetActiveScreening } from "../state.js";
import { api } from "../api.js";
import {
  ICONS,
  classBadgeHtml,
  confirmDialog,
  escapeHtml,
  formatBytes,
  formatDateTime,
  formatNumber,
  formatPercent,
  openModal,
  qualityBadgeHtml,
  showToast,
} from "../ui.js";

let filterState = {
  search: "",
  quality: "all",
  analysis: "all",
};

function matchesFilters(item) {
  const q = filterState.search.trim().toLowerCase();
  if (q) {
    const haystack = [
      `#${item.screening_id}`,
      item.screening_uid,
      item.patient_pseudonymous_id,
      item.predicted_label || "",
      item.referral_status || "",
    ]
      .join(" ")
      .toLowerCase();
    if (!haystack.includes(q)) return false;
  }

  if (filterState.quality !== "all") {
    const itemQ = item.quality_status ? item.quality_status.toLowerCase() : "pending";
    if (itemQ !== filterState.quality) return false;
  }

  if (filterState.analysis === "analyzed" && (item.predicted_class === null || item.predicted_class === undefined)) {
    return false;
  }
  if (filterState.analysis === "pending" && item.predicted_class !== null && item.predicted_class !== undefined) {
    return false;
  }
  return true;
}

export function renderHistory(container, { navigate, refreshHistory }) {
  const allItems = state.history.items || [];
  const filtered = allItems.filter(matchesFilters);

  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>Screening History</h2>
          <p>Browse, filter, inspect, or permanently delete pseudonymous local screening records from SQLite.</p>
        </div>
        <div class="page-header-actions">
          <button type="button" class="btn btn-secondary" id="histRefreshBtn">
            ${ICONS.refresh}
            <span>Refresh</span>
          </button>
          <a href="#new-screening" class="btn btn-primary">
            ${ICONS.upload}
            <span>New Screening</span>
          </a>
        </div>
      </div>

      ${
        state.history.error
          ? `<div class="alert alert-danger" role="alert">${ICONS.error}<div>Failed to load history: ${escapeHtml(state.history.error)}</div></div>`
          : ""
      }

      <article class="card">
        <div class="card-header">
          <div class="filters-bar" style="width:100%;">
            <div class="search-box">
              ${ICONS.search}
              <input
                type="search"
                id="histSearchInput"
                class="form-input"
                placeholder="Search by ID, UID, participant ID, or status..."
                value="${escapeHtml(filterState.search)}"
                aria-label="Search screening records"
              >
            </div>
            <select id="histQualityFilter" class="form-select" style="width:auto;" aria-label="Filter by quality status">
              <option value="all" ${filterState.quality === "all" ? "selected" : ""}>All Quality</option>
              <option value="acceptable" ${filterState.quality === "acceptable" ? "selected" : ""}>Acceptable</option>
              <option value="borderline" ${filterState.quality === "borderline" ? "selected" : ""}>Borderline</option>
              <option value="unsuitable" ${filterState.quality === "unsuitable" ? "selected" : ""}>Unsuitable</option>
              <option value="pending" ${filterState.quality === "pending" ? "selected" : ""}>Pending Check</option>
            </select>
            <select id="histAnalysisFilter" class="form-select" style="width:auto;" aria-label="Filter by analysis status">
              <option value="all" ${filterState.analysis === "all" ? "selected" : ""}>All Status</option>
              <option value="analyzed" ${filterState.analysis === "analyzed" ? "selected" : ""}>Analyzed</option>
              <option value="pending" ${filterState.analysis === "pending" ? "selected" : ""}>Pending Analysis</option>
            </select>
            <span class="badge badge-neutral">${filtered.length} / ${allItems.length} records</span>
          </div>
        </div>

        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Participant (Pseudo)</th>
                <th>Date</th>
                <th>Quality</th>
                <th>Category</th>
                <th>Confidence</th>
                <th>Workflow Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody id="histTableBody">
              ${
                filtered.length === 0
                  ? `<tr>
                      <td colspan="8">
                        <div class="empty-state">
                          ${ICONS.db}
                          <h3>${allItems.length === 0 ? "No screening records stored yet" : "No matching records"}</h3>
                          <p>${
                            allItems.length === 0
                              ? "Upload a retinal image from New Screening to create your first local record."
                              : "Adjust your search text or filter selections to see other records."
                          }</p>
                        </div>
                      </td>
                    </tr>`
                  : filtered
                      .map(
                        (item) => `
                        <tr>
                          <td><strong>#${item.screening_id}</strong><div style="font-size:0.72rem;color:var(--text-dim);">${escapeHtml(item.screening_uid)}</div></td>
                          <td>${escapeHtml(item.patient_pseudonymous_id)}</td>
                          <td style="white-space:nowrap;">${formatDateTime(item.created_at)}</td>
                          <td>${qualityBadgeHtml(item.quality_status)}</td>
                          <td>${classBadgeHtml(item.predicted_class, item.predicted_label)}</td>
                          <td style="font-variant-numeric:tabular-nums;">${item.confidence !== null && item.confidence !== undefined ? formatPercent(item.confidence) : "--"}</td>
                          <td>${escapeHtml(item.referral_status || "Awaiting analysis")}</td>
                          <td>
                            <div class="table-actions">
                              <button type="button" class="btn btn-secondary btn-sm" data-detail-id="${item.screening_id}">Details</button>
                              <button type="button" class="btn btn-ghost btn-sm" data-load-id="${item.screening_id}">Open</button>
                              <button type="button" class="btn btn-danger btn-sm" data-delete-id="${item.screening_id}" aria-label="Delete screening ${item.screening_id}">
                                ${ICONS.trash}
                              </button>
                            </div>
                          </td>
                        </tr>`
                      )
                      .join("")
              }
            </tbody>
          </table>
        </div>
      </article>
    </div>
  `;

  container.querySelector("#histSearchInput").addEventListener("input", (e) => {
    filterState.search = e.target.value;
    const pos = e.target.selectionStart;
    renderHistory(container, { navigate, refreshHistory });
    const nextInput = container.querySelector("#histSearchInput");
    if (nextInput) {
      nextInput.focus();
      try {
        nextInput.setSelectionRange(pos, pos);
      } catch {
        // ignore
      }
    }
  });

  container.querySelector("#histQualityFilter").addEventListener("change", (e) => {
    filterState.quality = e.target.value;
    renderHistory(container, { navigate, refreshHistory });
  });

  container.querySelector("#histAnalysisFilter").addEventListener("change", (e) => {
    filterState.analysis = e.target.value;
    renderHistory(container, { navigate, refreshHistory });
  });

  container.querySelector("#histRefreshBtn").addEventListener("click", async () => {
    await refreshHistory();
    renderHistory(container, { navigate, refreshHistory });
    showToast("History reloaded from SQLite.", "info", 2000);
  });

  container.querySelector("#histTableBody").addEventListener("click", async (e) => {
    const detailBtn = e.target.closest("[data-detail-id]");
    const loadBtn = e.target.closest("[data-load-id]");
    const deleteBtn = e.target.closest("[data-delete-id]");

    if (detailBtn) {
      const sid = Number(detailBtn.getAttribute("data-detail-id"));
      try {
        const d = await api.getScreeningDetail(sid);
        const qa = d.quality_assessment;
        const res = d.result;
        const ref = d.referral_record;
        openModal({
          title: `Screening #${d.screening_id} Details`,
          bodyHtml: `
            <div class="stack-md">
              <div class="media-frame" style="max-height:240px;">
                <img src="${escapeHtml(d.image_url)}" alt="Stored retinal fundus image for screening ${d.screening_id}">
              </div>
              <div class="kv-list">
                <div class="kv-row"><span class="kv-key">Screening UID</span><span class="kv-val"><code>${escapeHtml(d.screening_uid)}</code></span></div>
                <div class="kv-row"><span class="kv-key">Participant (Pseudo)</span><span class="kv-val">${escapeHtml(d.patient_pseudonymous_id)}</span></div>
                <div class="kv-row"><span class="kv-key">Region / Site Code</span><span class="kv-val">${escapeHtml(d.region_code || "--")}</span></div>
                <div class="kv-row"><span class="kv-key">Dimensions / Size</span><span class="kv-val">${d.width}&times;${d.height}px · ${formatBytes(d.file_size_bytes)}</span></div>
                <div class="kv-row"><span class="kv-key">Created At</span><span class="kv-val">${formatDateTime(d.created_at)}</span></div>
                <div class="kv-row"><span class="kv-key">Model Version</span><span class="kv-val"><code>${escapeHtml(d.model_version)}</code></span></div>
                <div class="kv-row"><span class="kv-key">Quality Status</span><span class="kv-val">${qa ? qualityBadgeHtml(qa.quality_status) : "Pending"}</span></div>
                ${
                  qa
                    ? `<div class="kv-row"><span class="kv-key">Brightness / Contrast / Blur</span><span class="kv-val">${formatNumber(qa.brightness_mean)} / ${formatNumber(qa.contrast_std)} / ${formatNumber(qa.blur_laplacian_var)}</span></div>`
                    : ""
                }
                <div class="kv-row"><span class="kv-key">AI Result</span><span class="kv-val">${res ? `${classBadgeHtml(res.predicted_class, res.predicted_label)} (${formatPercent(res.confidence)})` : "Not analyzed"}</span></div>
                ${
                  ref
                    ? `<div class="kv-row"><span class="kv-key">Workflow Referral</span><span class="kv-val">${escapeHtml(ref.referral_status)} (${escapeHtml(ref.priority_tier)})</span></div>`
                    : ""
                }
              </div>
              <p class="form-hint">${escapeHtml(d.disclaimer)}</p>
            </div>
          `,
          footerHtml: `
            <button type="button" class="btn btn-secondary" data-modal-close>Close</button>
            <button type="button" class="btn btn-primary" data-modal-open>Open in Workspace</button>
          `,
          onMount: (root, close) => {
            root.querySelector("[data-modal-open]").addEventListener("click", () => {
              close();
              hydrateActiveFromDetail(d);
              navigate(d.result ? "ai-analysis" : "new-screening");
            });
          },
        });
      } catch (err) {
        showToast(err.message, "error");
      }
    }

    if (loadBtn) {
      const sid = Number(loadBtn.getAttribute("data-load-id"));
      try {
        const detail = await api.getScreeningDetail(sid);
        hydrateActiveFromDetail(detail);
        navigate(detail.result ? "ai-analysis" : "new-screening");
      } catch (err) {
        showToast(err.message, "error");
      }
    }

    if (deleteBtn) {
      const sid = Number(deleteBtn.getAttribute("data-delete-id"));
      const confirmed = state.prefs.confirmBeforeDelete
        ? await confirmDialog({
            title: `Delete Screening #${sid}?`,
            message: `This will permanently delete record #${sid}, its stored retinal image, and any associated Grad-CAM heatmap files from local disk and SQLite. This action cannot be undone.`,
            confirmLabel: "Permanently Delete",
            danger: true,
          })
        : true;
      if (!confirmed) return;

      try {
        await api.deleteScreening(sid);
        if (state.active.screeningId === sid) {
          resetActiveScreening();
        }
        await refreshHistory();
        renderHistory(container, { navigate, refreshHistory });
        showToast(`Screening #${sid} deleted.`, "success");
      } catch (err) {
        showToast(err.message, "error");
      }
    }
  });
}
