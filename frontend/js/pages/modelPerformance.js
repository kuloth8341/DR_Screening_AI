import { DR_CLASSES } from "../state.js";
import { api } from "../api.js";
import { ICONS, escapeHtml, formatPercent } from "../ui.js";

function renderConfusionMatrix(cm) {
  if (!Array.isArray(cm) || cm.length === 0) {
    return `<p class="form-hint">No confusion matrix data present.</p>`;
  }
  let maxVal = 0;
  cm.forEach((row) => row.forEach((v) => { if (v > maxVal) maxVal = v; }));
  const cols = cm.length;

  let html = `<div class="cm-grid" style="grid-template-columns: 110px repeat(${cols}, minmax(56px, 1fr));">`;
  html += `<div class="cm-header">True \\ Pred</div>`;
  for (let c = 0; c < cols; c++) {
    const label = DR_CLASSES[c] ? DR_CLASSES[c].short : `C${c}`;
    html += `<div class="cm-header">${escapeHtml(label)}</div>`;
  }
  for (let r = 0; r < cols; r++) {
    const label = DR_CLASSES[r] ? DR_CLASSES[r].short : `C${r}`;
    html += `<div class="cm-header" style="justify-content:flex-end;padding-right:8px;">${escapeHtml(label)}</div>`;
    for (let c = 0; c < cols; c++) {
      const val = Number(cm[r][c] || 0);
      const alpha = maxVal > 0 ? 0.1 + (val / maxVal) * 0.72 : 0.08;
      const isDiag = r === c;
      const bg = isDiag
        ? `rgba(34, 211, 238, ${alpha.toFixed(2)})`
        : `rgba(148, 163, 184, ${(alpha * 0.45).toFixed(2)})`;
      const color = isDiag && alpha > 0.45 ? "#06131f" : "var(--text-primary)";
      html += `<div class="cm-cell" style="background:${bg};color:${color};" title="True ${r}, Predicted ${c}: ${val}">${val}</div>`;
    }
  }
  html += `</div>`;
  return html;
}

function renderMetricBars(perClass, field, extraClass = "") {
  return DR_CLASSES.map((c) => {
    const entry = perClass && perClass[c.label];
    const val = entry && entry[field] !== null && entry[field] !== undefined ? Number(entry[field]) : null;
    const pct = val !== null ? Math.max(0, Math.min(100, val * 100)) : 0;
    return `
      <div class="metric-bar-row">
        <span style="color:var(--text-secondary);">${c.id} · ${escapeHtml(c.short)}</span>
        <div class="metric-bar-track">
          <div class="metric-bar-fill ${extraClass}" style="width:${pct.toFixed(1)}%"></div>
        </div>
        <span style="text-align:right;font-variant-numeric:tabular-nums;color:var(--text-primary);font-weight:600;">
          ${val !== null ? formatPercent(val, 1) : "N/A"}
        </span>
      </div>
    `;
  }).join("");
}

export async function renderModelPerformance(container) {
  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>Model Performance</h2>
          <p>Verified evaluation metrics loaded strictly from saved evaluation artifacts. No metrics are invented or simulated.</p>
        </div>
        <button type="button" class="btn btn-secondary" id="mpReloadBtn">
          ${ICONS.refresh}
          <span>Reload Metrics</span>
        </button>
      </div>
      <div class="card">
        <div class="card-body" style="display:flex;align-items:center;gap:12px;color:var(--text-muted);">
          <span class="spinner" aria-hidden="true"></span>
          <span>Checking saved evaluation outputs...</span>
        </div>
      </div>
    </div>
  `;

  const [evalJson, trainJson] = await Promise.all([
    api.fetchSavedMetrics("/outputs/evaluation/evaluation_metrics.json"),
    api.fetchSavedMetrics("/outputs/training/training_summary.json"),
  ]);

  let source = null;
  let metrics = null;
  let cmPngUrl = null;
  if (evalJson && typeof evalJson.accuracy === "number") {
    source = "Held-out Evaluation (/outputs/evaluation/evaluation_metrics.json)";
    metrics = evalJson;
    cmPngUrl = "/outputs/evaluation/confusion_matrix.png";
  } else if (trainJson && trainJson.best_val_metrics && typeof trainJson.best_val_metrics.accuracy === "number") {
    source = `Best Validation Epoch ${trainJson.best_epoch || "--"} (/outputs/training/training_summary.json)`;
    metrics = trainJson.best_val_metrics;
    cmPngUrl = "/outputs/training/best_val_confusion_matrix.png";
  }

  if (!metrics) {
    container.innerHTML = `
      <div class="stack-lg page-enter">
        <div class="page-header">
          <div>
            <h2>Model Performance</h2>
            <p>Verified evaluation metrics loaded strictly from saved evaluation artifacts.</p>
          </div>
          <button type="button" class="btn btn-secondary" id="mpReloadBtn">
            ${ICONS.refresh}
            <span>Reload Metrics</span>
          </button>
        </div>

        <article class="card">
          <div class="card-body">
            <div class="empty-state">
              ${ICONS.chart}
              <h3>No saved evaluation results found</h3>
              <p>Neither <code>outputs/evaluation/evaluation_metrics.json</code> nor <code>outputs/training/training_summary.json</code> exists yet. Run training and evaluation to populate real accuracy, sensitivity, specificity, precision, F1-score, confusion matrix, ROC-AUC, and PR-AUC metrics.</p>
            </div>
            <pre class="code-block"><code>python -m model.train --train-csv dataset/train/labels.csv --train-images-dir dataset/train/images
python -m model.evaluate --csv dataset/test/labels.csv --images-dir dataset/test/images --checkpoint outputs/checkpoints/efficientnet_b0_dr.pth --output-dir outputs/evaluation</code></pre>
          </div>
        </article>
      </div>
    `;
    container.querySelector("#mpReloadBtn").addEventListener("click", () => renderModelPerformance(container));
    return;
  }

  const perClass = metrics.per_class || {};

  container.innerHTML = `
    <div class="stack-lg page-enter">
      <div class="page-header">
        <div>
          <h2>Model Performance</h2>
          <p>Source: <code>${escapeHtml(source)}</code> · ${escapeHtml(String(metrics.num_samples || 0))} evaluated samples.</p>
        </div>
        <button type="button" class="btn btn-secondary" id="mpReloadBtn">
          ${ICONS.refresh}
          <span>Reload Metrics</span>
        </button>
      </div>

      <section class="grid-kpi" aria-label="Headline evaluation metrics">
        <article class="kpi-card">
          <span class="kpi-label">Accuracy</span>
          <strong class="kpi-value">${formatPercent(metrics.accuracy, 2)}</strong>
          <span class="kpi-meta">Overall multiclass</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Sensitivity (Recall)</span>
          <strong class="kpi-value">${formatPercent(metrics.macro_sensitivity_recall, 2)}</strong>
          <span class="kpi-meta">Macro average</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Specificity</span>
          <strong class="kpi-value">${formatPercent(metrics.macro_specificity, 2)}</strong>
          <span class="kpi-meta">Macro average</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">F1-Score / Precision</span>
          <strong class="kpi-value compact">${formatPercent(metrics.macro_f1_score, 2)}</strong>
          <span class="kpi-meta">Precision: ${formatPercent(metrics.macro_precision, 2)}</span>
        </article>
      </section>

      <div class="grid-2">
        <article class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Confusion Matrix (5×5)</h3>
              <p class="card-subtitle">Rows = true DR category, columns = predicted category</p>
            </div>
            ${cmPngUrl ? `<a href="${cmPngUrl}" target="_blank" rel="noopener" class="btn btn-secondary btn-sm">Open PNG</a>` : ""}
          </div>
          <div class="card-body">
            ${renderConfusionMatrix(metrics.confusion_matrix)}
          </div>
        </article>

        <div class="stack-md">
          <article class="card">
            <div class="card-header">
              <div>
                <h3 class="card-title">ROC-AUC by Class (OvR)</h3>
                <p class="card-subtitle">Macro ROC-AUC: <strong>${metrics.macro_roc_auc !== null ? formatPercent(metrics.macro_roc_auc, 2) : "N/A"}</strong></p>
              </div>
            </div>
            <div class="card-body">
              <div class="metric-bar-chart">${renderMetricBars(perClass, "roc_auc")}</div>
              <p class="form-hint" style="margin-top:10px;">Displays saved per-class OvR AUC scalars from <code>evaluate.py</code> (no synthetic ROC curve points are interpolated).</p>
            </div>
          </article>

          <article class="card">
            <div class="card-header">
              <div>
                <h3 class="card-title">Precision-Recall AUC by Class</h3>
                <p class="card-subtitle">Macro PR-AUC: <strong>${metrics.macro_pr_auc !== null ? formatPercent(metrics.macro_pr_auc, 2) : "N/A"}</strong></p>
              </div>
            </div>
            <div class="card-body">
              <div class="metric-bar-chart">${renderMetricBars(perClass, "pr_auc", "pr")}</div>
              <p class="form-hint" style="margin-top:10px;">Displays saved per-class average precision scores from <code>evaluate.py</code>.</p>
            </div>
          </article>
        </div>
      </div>

      <article class="card">
        <div class="card-header">
          <h3 class="card-title">Per-Class Breakdown</h3>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Category</th>
                <th>Support</th>
                <th>Precision</th>
                <th>Recall / Sensitivity</th>
                <th>Specificity</th>
                <th>F1-Score</th>
                <th>ROC-AUC</th>
                <th>PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              ${DR_CLASSES.map((c) => {
                const row = perClass[c.label] || {};
                return `
                  <tr>
                    <td><strong>${c.id} · ${escapeHtml(c.label)}</strong></td>
                    <td>${row.support !== undefined ? row.support : "--"}</td>
                    <td>${row.precision !== undefined ? formatPercent(row.precision, 2) : "--"}</td>
                    <td>${row.recall_sensitivity !== undefined ? formatPercent(row.recall_sensitivity, 2) : "--"}</td>
                    <td>${row.specificity !== undefined ? formatPercent(row.specificity, 2) : "--"}</td>
                    <td>${row.f1_score !== undefined ? formatPercent(row.f1_score, 2) : "--"}</td>
                    <td>${row.roc_auc !== null && row.roc_auc !== undefined ? formatPercent(row.roc_auc, 2) : "N/A"}</td>
                    <td>${row.pr_auc !== null && row.pr_auc !== undefined ? formatPercent(row.pr_auc, 2) : "N/A"}</td>
                  </tr>
                `;
              }).join("")}
            </tbody>
          </table>
        </div>
      </article>
    </div>
  `;

  container.querySelector("#mpReloadBtn").addEventListener("click", () => renderModelPerformance(container));
}
