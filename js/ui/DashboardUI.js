import { calculateAccuracy, calculateMacroF1 } from "../ml/DatasetBuilder.js";

/**
 * Conecta controles visuales con modelos, hiperparámetros y HUD en vivo.
 */
export class DashboardUI {
  constructor(options = {}) {
    this.knn = options.knn;
    this.tree = options.tree;
    this.kmeans = options.kmeans;
    this.testSet = options.testSet ?? [];
    this.scene = options.scene;
    this.map = options.map;
    this.onAlgorithmChange = options.onAlgorithmChange ?? (() => {});
    this.onStart = options.onStart ?? (() => {});
    this.onPause = options.onPause ?? (() => {});
    this.onNewMap = options.onNewMap ?? (() => {});
    this.onSpeedChange = options.onSpeedChange ?? (() => {});
    this.onBenchmark = options.onBenchmark ?? (() => {});
    this.bindControls();
  }

  bindControls() {
    this.algorithmSelect = document.getElementById("algorithm-select");
    this.algorithmSelect?.addEventListener("change", (event) =>
      this.onAlgorithmChange(event.target.value));

    document.getElementById("start-button")?.addEventListener("click", this.onStart);
    document.getElementById("pause-button")?.addEventListener("click", this.onPause);
    document.getElementById("new-map-button")?.addEventListener("click", this.onNewMap);
    document.getElementById("benchmark-button")?.addEventListener("click", () =>
      this.onBenchmark());

    const speed = document.getElementById("speed-slider");
    speed?.addEventListener("input", (event) => {
      const value = Number(event.target.value);
      document.getElementById("speed-output").textContent = `${value}×`;
      this.onSpeedChange(value);
    });

    const knnK = document.getElementById("knn-k");
    knnK?.addEventListener("input", (event) => {
      const value = Number(event.target.value);
      document.getElementById("knn-k-output").textContent = value;
      this.knn?.setK(value);
      this.updateKnnBadge(value);
      this.reevaluateLiveMetrics();
    });

    const treeDepth = document.getElementById("tree-depth");
    treeDepth?.addEventListener("input", (event) => {
      const value = Number(event.target.value);
      document.getElementById("tree-depth-output").textContent = value;
      if (this.tree) {
        this.tree.setMaxDepth(value);
        const training = this.trainingData ?? [];
        if (training.length) this.tree.fit(
          training.map((sample) => sample.state ?? sample.stateVector),
          training.map((sample) => sample.action ?? sample.label),
        );
      }
      this.updateTreeBadge(value);
      this.reevaluateLiveMetrics();
    });

    const clusterK = document.getElementById("cluster-k");
    clusterK?.addEventListener("input", (event) => {
      const value = Number(event.target.value);
      const output = document.getElementById("cluster-k-output");
      if (output) output.textContent = value;
      this.updateKMeans(value);
    });
  }

  setTrainingData(training) {
    this.trainingData = training;
  }

  updateKnnBadge(k) {
    const badge = document.getElementById("knn-state");
    if (!badge) return;
    badge.className = "state-badge generalization";
    badge.textContent = k <= 3 ? "Generalización" :
      k <= 8 ? "Zona equilibrada" : "Riesgo local";
  }

  updateTreeBadge(depth) {
    const badge = document.getElementById("tree-state");
    if (!badge) return;
    badge.className = "state-badge balanced";
    badge.textContent = depth <= 2 ? "Underfitting" :
      depth >= 8 ? "Overfitting" : "Balanceado";
  }

  updateKMeans(k) {
    if (!this.kmeans || !this.map?.victims?.length) return;
    this.kmeans.setK(k);
    this.kmeans.fit(this.map.victims, 42);
    const clusters = this.kmeans.centroids.map((_, clusterIndex) =>
      this.map.victims.filter((point) =>
        this.kmeans.predict([point.x, point.z]) === clusterIndex));
    this.scene?.renderClusters(clusters, this.kmeans.centroids);
    const silhouette = this.kmeans.calculateSilhouette(this.map.victims);
    const badge = document.getElementById("cluster-state");
    if (badge) badge.textContent = `Silhouette ${silhouette.toFixed(2)}`;
  }

  reevaluateLiveMetrics() {
    if (!this.testSet.length) return;
    const testX = this.testSet.map((sample) => sample.state ?? sample.stateVector);
    const testY = this.testSet.map((sample) => sample.action ?? sample.label);
    const knnPred = testX.map((state) => this.knn?.predict(state));
    const treePred = testX.map((state) => this.tree?.predict(state));
    if (typeof this.onLiveMetrics === "function") {
      this.onLiveMetrics({
        knnAccuracy: calculateAccuracy(testY, knnPred),
        knnF1: calculateMacroF1(testY, knnPred),
        treeAccuracy: calculateAccuracy(testY, treePred),
        treeF1: calculateMacroF1(testY, treePred),
      });
    }
  }

  setMap(map) {
    this.map = map;
  }

  setModelStatus(status, text) {
    const element = document.getElementId?.("model-status");
    const actual = document.getElementById("model-status");
    if (!actual) return;
    actual.classList.remove("ready", "error");
    if (status) actual.classList.add(status);
    const label = document.getElementById("model-status-text");
    if (label) label.textContent = text;
  }

  setBenchmarkProgress(progress, text) {
    const bar = document.getElementById("benchmark-progress-bar");
    const label = document.getElementById("benchmark-progress-text");
    const button = document.getElementById("benchmark-button");
    if (bar) bar.style.width = `${progress}%`;
    if (label) label.textContent = text;
    if (button) button.disabled = progress > 0 && progress < 100;
  }

  updateHUD({ rescued = 0, battery = 100, steps = 0, time = 0 } = {}) {
    const rescuedHud = document.getElementById("rescued-hud");
    const batteryHud = document.getElementById("battery-hud");
    const batteryBar = document.getElementById("battery-bar");
    const stepsHud = document.getElementById("steps-hud");
    const timeHud = document.getElementById("time-hud");
    if (rescuedHud) rescuedHud.textContent = `${rescued}/4`;
    if (batteryHud) batteryHud.textContent = `${Math.round(battery)}%`;
    if (batteryBar) {
      batteryBar.style.width = `${Math.max(0, battery)}%`;
      batteryBar.style.background = battery > 60 ? "#34d399" :
        battery > 25 ? "#fbbf24" : "#fb7185";
    }
    if (stepsHud) stepsHud.textContent = steps;
    if (timeHud) timeHud.textContent = Math.round(time);
  }

  setupRevealAnimations() {
    if (!("IntersectionObserver" in window)) {
      document.querySelectorAll(".reveal").forEach((element) =>
        element.classList.add("visible"));
      return;
    }
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12 });
    document.querySelectorAll(".reveal").forEach((element) =>
      observer.observe(element));
  }
}

export default DashboardUI;
