/**
 * Renderiza y anima la matriz comparativa del benchmark.
 */
export class ResultsTable {
  constructor(tbodyId = "results-tbody", options = {}) {
    this.tbody = document.getElementById(tbodyId);
    this.runBadge = document.getElementById(options.runBadgeId ?? "run-badge");
  }

  parseMetric(value) {
    if (typeof value !== "string") return { mean: Number(value) || 0, std: 0 };
    const match = value.match(/(-?\d+(?:\.\d+)?)\s*±\s*(-?\d+(?:\.\d+)?)/);
    return match
      ? { mean: Number(match[1]), std: Number(match[2]) }
      : { mean: Number(value) || 0, std: 0 };
  }

  formatMetric(value, suffix = "") {
    const parsed = this.parseMetric(value);
    return `${parsed.mean.toFixed(2)}${parsed.std ? ` ± ${parsed.std.toFixed(2)}` : ""}${suffix}`;
  }

  render(results) {
    if (!results || !this.tbody) return;
    const rows = [
      { key: "reactive", name: "Modo Base", block: "Base", silhouette: "—" },
      { key: "bfs", name: "BFS", block: "Bloque 1", silhouette: "—" },
      { key: "astar", name: "A*", block: "Bloque 1", silhouette: "—" },
      { key: "knn", name: "KNN", block: "Bloque 2", silhouette: "—" },
      { key: "tree", name: "Árbol de Decisión", block: "Bloque 2", silhouette: "—" },
      { key: "mlp", name: "MLP", block: "Bloque 2", silhouette: "—" },
      { key: "kmeans", name: "K-Means + A*", block: "Bloque 2", silhouette: "Clúster" },
    ];

    const batteryMeans = rows.map((row) =>
      this.parseMetric(results[row.key]?.batteryRemaining).mean);
    const timeMeans = rows.map((row) =>
      this.parseMetric(results[row.key]?.timeMs).mean);
    const maxBattery = Math.max(...batteryMeans, 1);
    const maxTime = Math.max(...timeMeans, 1);
    const bestBattery = batteryMeans.indexOf(Math.max(...batteryMeans));
    const bestTime = timeMeans.indexOf(Math.min(...timeMeans));

    this.tbody.innerHTML = rows.map((row, index) => {
      const result = results[row.key] ?? {};
      const battery = this.parseMetric(result.batteryRemaining);
      const time = this.parseMetric(result.timeMs);
      const batteryWidth = (battery.mean / maxBattery) * 100;
      const timeWidth = (time.mean / maxTime) * 100;
      const winnerBattery = index === bestBattery ? '<span class="winner-badge">EFICIENTE</span>' : "";
      const winnerTime = index === bestTime ? '<span class="winner-badge">RÁPIDO</span>' : "";
      const silhouette = row.key === "kmeans"
        ? (result.silhouette ?? "—")
        : "—";
      return `
        <tr>
          <td class="tech-name">${row.name}${winnerBattery}${winnerTime}</td>
          <td><span class="block-badge">${row.block}</span></td>
          <td>${typeof result.accuracy === "number" ? result.accuracy.toFixed(3) : "—"}</td>
          <td>${typeof result.macroF1 === "number" ? result.macroF1.toFixed(3) : "—"}</td>
          <td>${silhouette === "—" ? silhouette : this.formatMetric(silhouette)}</td>
          <td>${result.victimsRescued ?? "—"}</td>
          <td>
            <div class="metric-bar">
              <span>${battery.mean.toFixed(1)}%</span>
              <span class="metric-bar-track"><span data-bar="${batteryWidth.toFixed(1)}"></span></span>
            </div>
          </td>
          <td>${result.nodesExpandedOrSteps ?? "—"}</td>
          <td>
            <div class="metric-bar">
              <span>${time.mean.toFixed(1)} ms</span>
              <span class="metric-bar-track"><span data-bar="${(100 - timeWidth).toFixed(1)}"></span></span>
            </div>
          </td>
        </tr>`;
    }).join("");

    requestAnimationFrame(() => {
      for (const bar of this.tbody.querySelectorAll("[data-bar]")) {
        bar.style.width = `${bar.dataset.bar}%`;
      }
      for (const cell of this.tbody.querySelectorAll("td")) {
        cell.animate(
          [
            { opacity: 0, transform: "translateY(6px)" },
            { opacity: 1, transform: "translateY(0)" },
          ],
          { duration: 420, easing: "ease-out" },
        );
      }
    });
    if (this.runBadge) this.runBadge.textContent = "30 CORRIDAS COMPLETADAS";
  }

  setRunning(progress, text) {
    if (this.runBadge) this.runBadge.textContent =
      progress >= 100 ? "30 CORRIDAS COMPLETADAS" : `BENCHMARK ${progress}%`;
  }
}

export default ResultsTable;
