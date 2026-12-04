let chartInstance = null;
let evalChartInstance = null;
let lastSensors = {};
let lastCycles = [];

async function init() {
  await Promise.all([loadEngines(), loadMetrics(), loadEvaluation()]);
}

async function loadEngines() {
  const res = await fetch("/api/engines");
  const data = await res.json();
  const select = document.getElementById("engineSelect");
  select.innerHTML = data.engines
    .map((id) => `<option value="${id}">Engine #${id}</option>`)
    .join("");
}

async function loadMetrics() {
  const res = await fetch("/api/metrics");
  const data = await res.json();
  const tbody = document.querySelector("#metricsTable tbody");
  tbody.innerHTML = data.metrics
    .map(
      (row) => `
      <tr>
        <td>${row.model}</td>
        <td>${row.rmse}</td>
        <td>${row.mae}</td>
        <td>${row.nasa_score}</td>
      </tr>`
    )
    .join("");
}

function showError(msg) {
  const box = document.getElementById("errorBox");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function renderPrediction(data) {
  showError("");
  document.getElementById("resultCard").classList.remove("hidden");
  document.getElementById("rulValue").textContent = `${data.predicted_rul} cycles`;
  document.getElementById("modelName").textContent = data.model;

  const badge = document.getElementById("statusBadge");
  badge.textContent = data.status;
  badge.className = `badge ${data.status}`;

  lastCycles = data.cycles || [];
  lastSensors = data.sensors || {};

  const sensorSelect = document.getElementById("sensorSelect");
  const sensorNames = Object.keys(lastSensors);
  sensorSelect.innerHTML = sensorNames
    .map((s) => `<option value="${s}">${s}</option>`)
    .join("");

  if (sensorNames.length > 0) {
    drawSensorChart(sensorNames[0]);
  }
}

function drawSensorChart(sensorName) {
  const ctx = document.getElementById("sensorChart").getContext("2d");
  if (chartInstance) {
    chartInstance.destroy();
  }
  chartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: lastCycles,
      datasets: [
        {
          label: sensorName,
          data: lastSensors[sensorName] || [],
          borderColor: "#2563eb",
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.15,
        },
      ],
    },
    options: {
      responsive: true,
      scales: {
        x: { title: { display: true, text: "Cycle" } },
        y: { title: { display: true, text: sensorName } },
      },
    },
  });
}

document.getElementById("predictEngineBtn").addEventListener("click", async () => {
  const engineId = Number(document.getElementById("engineSelect").value);
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ engine_id: engineId }),
  });
  const data = await res.json();
  if (!res.ok) return showError(data.error || "Request failed");
  renderPrediction(data);
});

document.getElementById("predictCsvBtn").addEventListener("click", async () => {
  const fileInput = document.getElementById("csvFile");
  if (!fileInput.files.length) return showError("Please choose a CSV file first.");

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  const res = await fetch("/api/predict", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) return showError(data.error || "CSV prediction failed");
  renderPrediction(data);
});

document.getElementById("sensorSelect").addEventListener("change", (e) => {
  drawSensorChart(e.target.value);
});

async function loadEvaluation() {
  const res = await fetch("/api/evaluation");
  if (!res.ok) return;
  const report = await res.json();
  renderEvaluation(report);
}

function renderEvaluation(report) {
  const bm = report.best_model_metrics || {};
  const statsEl = document.getElementById("evalStats");
  const kpis = [
    ["Best Model", bm.model ?? "--"],
    ["RMSE", bm.rmse ?? "--"],
    ["MAE", bm.mae ?? "--"],
    ["R² Score", bm.r2 ?? "--"],
    ["NASA Score", bm.nasa_score ?? "--"],
    ["Status Accuracy", bm.status_accuracy_pct != null ? `${bm.status_accuracy_pct}%` : "--"],
    ["Within ±10 Cycles", bm.within_10_pct != null ? `${bm.within_10_pct}%` : "--"],
    ["Mean Bias", bm.mean_error != null ? `${bm.mean_error > 0 ? "+" : ""}${bm.mean_error}` : "--"],
  ];

  statsEl.innerHTML = kpis
    .map(
      ([label, value]) => `
      <div class="eval-stat">
        <span class="label">${label}</span>
        <strong>${value}</strong>
      </div>`
    )
    .join("");

  const cm = report.confusion_matrix || {};
  const labels = report.status_labels || ["green", "yellow", "red"];
  document.querySelector("#confusionTable tbody").innerHTML = labels
    .map((trueLbl) => {
      const row = cm[trueLbl] || {};
      return `
        <tr>
          <td><span class="badge ${trueLbl}">${trueLbl}</span></td>
          <td>${row.green ?? 0}</td>
          <td>${row.yellow ?? 0}</td>
          <td>${row.red ?? 0}</td>
        </tr>`;
    })
    .join("");

  const worst = (report.worst_engines || []).slice(0, 5);
  document.querySelector("#worstEnginesTable tbody").innerHTML = worst
    .map(
      (w) => `
      <tr>
        <td>#${w.unit_id}</td>
        <td>${w.true_rul}</td>
        <td>${w.best_model_pred}</td>
        <td>${w.best_model_error > 0 ? "+" : ""}${w.best_model_error}</td>
        <td>${w.true_status} → ${w.best_model_status}</td>
      </tr>`
    )
    .join("");

  drawEvaluationChart(report.per_engine || []);
}

function drawEvaluationChart(perEngine) {
  const ctx = document.getElementById("evalScatterChart").getContext("2d");
  if (evalChartInstance) {
    evalChartInstance.destroy();
  }
  const points = perEngine.map((row) => ({
    x: row.true_rul,
    y: row.best_model_pred,
    unitId: row.unit_id,
  }));

  evalChartInstance = new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Test Engines (Predicted vs True)",
          data: points,
          backgroundColor: "rgba(37, 99, 235, 0.75)",
          pointRadius: 4,
        },
        {
          label: "Ideal (y = x)",
          type: "line",
          data: [
            { x: 0, y: 0 },
            { x: 125, y: 125 },
          ],
          borderColor: "#16a34a",
          borderDash: [6, 4],
          borderWidth: 2,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        tooltip: {
          callbacks: {
            label: (context) => {
              const raw = context.raw;
              if (raw.unitId) {
                return `Engine #${raw.unitId}: True=${raw.x}, Pred=${raw.y}`;
              }
              return `Ideal: ${raw.x}`;
            },
          },
        },
      },
      scales: {
        x: { title: { display: true, text: "True RUL (cycles)" }, min: 0, max: 130 },
        y: { title: { display: true, text: "Predicted RUL (cycles)" }, min: 0, max: 130 },
      },
    },
  });
}

document.getElementById("runEvalBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runEvalBtn");
  btn.disabled = true;
  btn.textContent = "Evaluating...";
  try {
    const res = await fetch("/api/evaluate", { method: "POST" });
    const data = await res.json();
    if (!res.ok) return showError(data.error || "Evaluation failed");
    showError("");
    renderEvaluation(data);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Evaluator";
  }
});

init();
