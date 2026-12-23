import { api } from "./api.js";
import { state } from "./state.js";
import { renderDashboard } from "./pages/dashboard.js";
import { renderNewScreening } from "./pages/newScreening.js";
import { renderAiAnalysis } from "./pages/aiAnalysis.js";
import { renderExplainableAi } from "./pages/explainableAi.js";
import { renderHistory } from "./pages/history.js";
import { renderModelPerformance } from "./pages/modelPerformance.js";
import { renderSettingsAbout } from "./pages/settingsAbout.js";

const ROUTES = {
  dashboard: { title: "Dashboard", render: renderDashboard },
  "new-screening": { title: "New Screening", render: renderNewScreening },
  "ai-analysis": { title: "AI Analysis", render: renderAiAnalysis },
  "explainable-ai": { title: "Explainable AI", render: renderExplainableAi },
  history: { title: "Screening History", render: renderHistory },
  "model-performance": { title: "Model Performance", render: renderModelPerformance },
  "settings-about": { title: "Settings & About", render: renderSettingsAbout },
};

const pageContainer = document.getElementById("pageContainer");
const topbarTitle = document.getElementById("topbarTitle");
const topbarModelPill = document.getElementById("topbarModelPill");
const topbarDevicePill = document.getElementById("topbarDevicePill");
const sidebar = document.getElementById("sidebar");
const sidebarBackdrop = document.getElementById("sidebarBackdrop");
const mobileMenuBtn = document.getElementById("mobileMenuBtn");
const navLinks = Array.from(document.querySelectorAll(".nav-link[data-route]"));

function setSidebarOpen(isOpen) {
  sidebar.classList.toggle("open", isOpen);
  sidebarBackdrop.classList.toggle("visible", isOpen);
  mobileMenuBtn.setAttribute("aria-expanded", String(isOpen));
}

function updateTopbarPills() {
  if (!state.apiOnline || !state.health) {
    topbarModelPill.className = "status-pill pill-danger";
    topbarModelPill.innerHTML = `<span class="status-dot"></span><span>API Offline</span>`;
    topbarDevicePill.textContent = "Device: --";
    return;
  }

  topbarDevicePill.textContent = `Device: ${state.health.device.toUpperCase()}`;
  if (state.health.model_loaded) {
    topbarModelPill.className = "status-pill pill-success";
    topbarModelPill.innerHTML = `<span class="status-dot"></span><span>Model Ready</span>`;
  } else {
    topbarModelPill.className = "status-pill pill-warning";
    topbarModelPill.innerHTML = `<span class="status-dot"></span><span>Model Not Trained</span>`;
  }
}

async function refreshSystemStatus() {
  try {
    const [health, modelInfo] = await Promise.all([
      api.getHealth(),
      api.getModelInfo(),
    ]);
    state.apiOnline = true;
    state.health = health;
    state.modelInfo = modelInfo;
  } catch {
    state.apiOnline = false;
    state.health = null;
    state.modelInfo = null;
  }
  updateTopbarPills();
}

async function refreshHistory() {
  try {
    const data = await api.getHistory(200, 0);
    state.history.total = data.total;
    state.history.items = data.items || [];
    state.history.loaded = true;
    state.history.error = null;
  } catch (err) {
    state.history.error = err.message;
  }
}

async function refreshAll() {
  await Promise.all([refreshSystemStatus(), refreshHistory()]);
}

function resolveRouteFromHash() {
  const raw = (window.location.hash || "").replace(/^#\/?/, "").trim().toLowerCase();
  return ROUTES[raw] ? raw : "dashboard";
}

function renderCurrentRoute({ focusMain = false } = {}) {
  const routeKey = resolveRouteFromHash();
  const route = ROUTES[routeKey];
  state.currentRoute = routeKey;

  topbarTitle.textContent = route.title;
  document.title = `${route.title} — DR Screening AI`;

  navLinks.forEach((link) => {
    const active = link.getAttribute("data-route") === routeKey;
    link.classList.toggle("active", active);
    if (active) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  });

  route.render(pageContainer, {
    navigate,
    refreshAll,
    refreshHistory,
    refreshSystemStatus,
  });

  if (focusMain) {
    pageContainer.focus({ preventScroll: true });
  }
  window.scrollTo({ top: 0, behavior: "auto" });
}

function navigate(routeKey) {
  const target = ROUTES[routeKey] ? routeKey : "dashboard";
  const nextHash = `#${target}`;
  setSidebarOpen(false);
  if (window.location.hash === nextHash) {
    renderCurrentRoute({ focusMain: true });
  } else {
    window.location.hash = nextHash;
  }
}

// Navigation & responsive menu events
window.addEventListener("hashchange", () => {
  setSidebarOpen(false);
  renderCurrentRoute({ focusMain: false });
});

mobileMenuBtn.addEventListener("click", () => {
  setSidebarOpen(!sidebar.classList.contains("open"));
});

sidebarBackdrop.addEventListener("click", () => setSidebarOpen(false));

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && sidebar.classList.contains("open")) {
    setSidebarOpen(false);
    mobileMenuBtn.focus();
  }
});

// Boot application
async function init() {
  renderCurrentRoute();
  await refreshAll();
  renderCurrentRoute();
}

init();
