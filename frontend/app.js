(function () {
  const DATA = window.BANKNIFTY_DATA;
  const REGIME_COLOR = { Low: "#3B82F6", Medium: "#F0B429", High: "#E5484D" };

  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
  const pct = (v, d = 1) => (v === null || v === undefined) ? "—" : (Number(v) * 100).toFixed(d) + "%";

  document.getElementById("title").textContent = DATA.meta.instrument.split(" ")[0];
  document.getElementById("date-range").textContent = `${DATA.meta.date_start} → ${DATA.meta.date_end}`;
  document.getElementById("n-days").textContent = DATA.meta.n_days.toLocaleString();

  // ---------------- signal strip ----------------
  const s = DATA.latest_signal;
  const dirBadge = (p) => p === null ? "" :
    `<span class="badge ${p >= 0.5 ? "up" : "down"}">${p >= 0.5 ? "▲ UP" : "▼ DOWN"} ${pct(p)}</span>`;

  document.getElementById("signal-strip").innerHTML = `
    <div class="sig-card"><div class="label">Last close (${s.date})</div><div class="value">${Number(s.close).toLocaleString()}</div></div>
    <div class="sig-card"><div class="label">Vol regime (20d)</div><div class="value small"><span class="badge ${s.regime}">${s.regime}</span></div></div>
    <div class="sig-card"><div class="label">20d volatility (ann.)</div><div class="value">${fmt(s.vol_20d, 1)}%</div></div>
    <div class="sig-card"><div class="label">RSI (14)</div><div class="value">${fmt(s.rsi_14, 1)}</div></div>
    <div class="sig-card"><div class="label">Ensemble signal</div><div class="value small">${dirBadge(s.ensemble_prob_up)}</div></div>
    <div class="sig-card"><div class="label">LR / RF prob. up</div><div class="value small">${pct(s.lr_prob_up)} / ${pct(s.rf_prob_up)}</div></div>
  `;

  // ---------------- shared helpers ----------------
  const series = DATA.series;
  const gridColor = "rgba(255,255,255,0.06)";
  const tickColor = "#8B939B";
  Chart.defaults.font.family = "'JetBrains Mono', monospace";
  Chart.defaults.font.size = 11;
  Chart.defaults.color = tickColor;

  function sliceLast(n) {
    return n >= series.length ? series : series.slice(series.length - n);
  }

  function thinLabels(labels, maxTicks = 10) {
    const step = Math.max(1, Math.ceil(labels.length / maxTicks));
    return labels.map((l, i) => (i % step === 0 ? l : ""));
  }

  // ---------------- price chart ----------------
  const priceCtx = document.getElementById("priceChart");
  let priceChart;

  function renderPriceChart(n) {
    const d = sliceLast(n);
    const labels = d.map(r => r.date);
    if (priceChart) priceChart.destroy();
    priceChart = new Chart(priceCtx, {
      type: "line",
      data: {
        labels,
        datasets: [
          { label: "Close", data: d.map(r => r.close), borderColor: "#E7E9EA", borderWidth: 1.5, pointRadius: 0, tension: 0 },
          { label: "SMA 20", data: d.map(r => r.sma_20), borderColor: "#3B82F6", borderWidth: 1.2, pointRadius: 0, tension: 0, borderDash: [3, 3] },
          { label: "SMA 50", data: d.map(r => r.sma_50), borderColor: "#F0B429", borderWidth: 1.2, pointRadius: 0, tension: 0, borderDash: [3, 3] },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#171C24", borderColor: "#232A34", borderWidth: 1,
            titleColor: "#E7E9EA", bodyColor: "#8B939B",
            callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y?.toLocaleString(undefined, { maximumFractionDigits: 2 })}` },
          },
        },
        scales: {
          x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
          y: { grid: { color: gridColor }, ticks: { callback: (v) => v.toLocaleString() } },
        },
      },
    });
    renderRibbon(d);
    renderLegendRow();
  }

  function renderLegendRow() {
    const legend = document.createElement("div");
  }

  // ---------------- regime ribbon (custom canvas strip) ----------------
  function renderRibbon(d) {
    const canvas = document.getElementById("ribbon");
    const dpr = window.devicePixelRatio || 1;
    const cssWidth = canvas.parentElement.clientWidth;
    const cssHeight = 20;
    canvas.width = cssWidth * dpr;
    canvas.height = cssHeight * dpr;
    canvas.style.width = cssWidth + "px";
    canvas.style.height = cssHeight + "px";
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssWidth, cssHeight);
    const w = cssWidth / d.length;
    d.forEach((row, i) => {
      ctx.fillStyle = row.regime ? REGIME_COLOR[row.regime] : "#232A34";
      ctx.fillRect(i * w, 0, Math.ceil(w) + 0.5, cssHeight);
    });
  }

  document.getElementById("range-toggle").addEventListener("click", (e) => {
    if (e.target.tagName !== "BUTTON") return;
    document.querySelectorAll("#range-toggle button").forEach(b => b.classList.remove("active"));
    e.target.classList.add("active");
    renderPriceChart(Number(e.target.dataset.n));
  });

  renderPriceChart(252);
  window.addEventListener("resize", () => {
    const active = document.querySelector("#range-toggle button.active");
    renderRibbon(sliceLast(Number(active.dataset.n)));
  });

  // ---------------- probability chart ----------------
  const probSeries = series.filter(r => r.rf_prob_up !== null);
  const probLast = probSeries.slice(-300);
  new Chart(document.getElementById("probChart"), {
    type: "line",
    data: {
      labels: probLast.map(r => r.date),
      datasets: [
        { label: "Logistic regression", data: probLast.map(r => r.lr_prob_up), borderColor: "#3B82F6", borderWidth: 1.2, pointRadius: 0 },
        { label: "Random forest", data: probLast.map(r => r.rf_prob_up), borderColor: "#F0B429", borderWidth: 1.2, pointRadius: 0 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          display: true, position: "top", align: "end",
          labels: { color: "#8B939B", boxWidth: 10, boxHeight: 10, usePointStyle: false, padding: 12 },
        },
        tooltip: {
          backgroundColor: "#171C24", borderColor: "#232A34", borderWidth: 1,
          titleColor: "#E7E9EA", bodyColor: "#8B939B",
          callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${(ctx.parsed.y * 100).toFixed(1)}%` },
        },
        annotation: undefined,
      },
      scales: {
        x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
        y: { min: 0.2, max: 0.8, grid: { color: gridColor }, ticks: { callback: (v) => (v * 100).toFixed(0) + "%" } },
      },
    },
    plugins: [{
      id: "thresholdLine",
      afterDraw(chart) {
        const { ctx, chartArea, scales } = chart;
        const y = scales.y.getPixelForValue(0.5);
        ctx.save();
        ctx.strokeStyle = "#5B636D";
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(chartArea.left, y);
        ctx.lineTo(chartArea.right, y);
        ctx.stroke();
        ctx.restore();
      },
    }],
  });

  // ---------------- feature importance ----------------
  const fiList = document.getElementById("fi-list");
  const fiEntries = Object.entries(DATA.feature_importance);
  const maxFi = Math.max(...fiEntries.map(([, v]) => v));
  fiList.innerHTML = fiEntries.map(([name, val]) => `
    <div class="fi-row">
      <div class="fi-name">${name}</div>
      <div class="fi-bar-track"><div class="fi-bar" style="width:${(val / maxFi * 100).toFixed(1)}%"></div></div>
      <div class="fi-val">${(val * 100).toFixed(1)}%</div>
    </div>`).join("");

  // ---------------- model metrics ----------------
  const metricsGrid = document.getElementById("metrics-grid");
  const nameMap = { logistic_regression: "Logistic regression", random_forest: "Random forest" };
  metricsGrid.innerHTML = Object.entries(DATA.model_metrics).map(([key, m]) => `
    <div class="model-card">
      <h4>${nameMap[key] || key}</h4>
      <table>
        <tr><td>Accuracy</td><td class="v">${pct(m.accuracy)}</td></tr>
        <tr><td>Precision</td><td class="v">${pct(m.precision)}</td></tr>
        <tr><td>Recall</td><td class="v">${pct(m.recall)}</td></tr>
        <tr><td>ROC AUC</td><td class="v">${fmt(m.roc_auc, 3)}</td></tr>
        <tr><td>Baseline up-rate</td><td class="v">${pct(m.baseline_up_rate)}</td></tr>
        <tr><td>Out-of-sample days</td><td class="v">${m.n_predictions}</td></tr>
      </table>
    </div>`).join("");

  // ---------------- regime stats ----------------
  const rt = DATA.regime_stats;
  const order = ["Low", "Medium", "High"];
  let rows = `<tr><th>Regime</th><th>Days</th><th>Avg run (days)</th><th>→ Low</th><th>→ Medium</th><th>→ High</th></tr>`;
  order.forEach(r => {
    const trans = rt.transition_matrix[r] || {};
    rows += `<tr>
      <td><span class="badge ${r}">${r}</span></td>
      <td>${rt.counts[r] ?? 0}</td>
      <td>${fmt(rt.avg_run_length_days[r], 1)}</td>
      <td>${pct(trans.Low ?? 0)}</td>
      <td>${pct(trans.Medium ?? 0)}</td>
      <td>${pct(trans.High ?? 0)}</td>
    </tr>`;
  });
  document.getElementById("regime-table").innerHTML = rows;

  // ---------------- footer ----------------
  document.getElementById("footer").innerHTML = `
    <b>Methodology:</b> features are computed causally from OHLCV data (rolling volatility, momentum, RSI, MACD,
    Bollinger %B, moving-average distances). Volatility regimes use expanding-window tertiles of 20-day realized
    volatility, so no future data leaks into a day's regime label. Directional models are evaluated walk-forward
    (trained on an expanding window, retrained every ~20 days) so every plotted probability is genuinely out-of-sample.
    <br><br>
    <b>Data:</b> ${DATA.meta.note} Swap in real daily OHLCV data by replacing <code>data/banknifty_daily.csv</code>
    and re-running <code>python -m src.pipeline</code> — everything downstream regenerates automatically.
    <br><br>
    This is a research/education scaffold, not investment advice. Past performance (real or simulated) does not
    predict future results.
  `;
})();
