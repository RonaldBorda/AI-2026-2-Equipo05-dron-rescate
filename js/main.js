import { MapGenerator } from "./core/MapGenerator.js";
import { DroneAgent } from "./core/DroneAgent.js";
import { astar, bfs, reactiveStep } from "./core/Pathfinding.js";
import {
  generateDataset,
  trainTestSplit,
} from "./ml/DatasetBuilder.js";
import KNN from "./ml/KNN.js";
import DecisionTree from "./ml/DecisionTree.js";
import MLPModel from "./ml/MLPModel.js";
import KMeans from "./ml/KMeans.js";
import Benchmark from "./ml/Benchmark.js";
import SceneManager from "./scene/SceneManager.js";
import DashboardUI from "./ui/DashboardUI.js";
import ResultsTable from "./ui/ResultsTable.js";

const state = {
  seed: 1,
  map: null,
  drone: null,
  algorithm: "reactive",
  knn: null,
  tree: null,
  mlp: null,
  mlpStatus: "idle",
  kmeans: null,
  dataset: [],
  training: [],
  testSet: [],
  inferTime: 0,
  lastAction: null,
  lastMoved: false,
};

const scene = new SceneManager(document.getElementById("scene-container"), {
  mapSize: 20,
  animationSpeed: 2,
});

const resultsTable = new ResultsTable();

function distance(a, b) {
  return Math.abs(a.x - b.x) + Math.abs(a.z - b.z);
}

function getNextVictim() {
  const remaining = state.map.victims.filter((victim) => !victim.rescued);
  if (!remaining.length) return null;

  if (state.algorithm === "kmeans" && state.kmeans) {
    const ranked = state.kmeans.priority(state.drone);
    const ordered = [];
    for (const rankedCluster of ranked) {
      const clusterVictims = remaining
        .filter((victim) =>
          state.kmeans.predict([victim.x, victim.z]) === rankedCluster.cluster)
        .sort((a, b) => distance(state.drone, a) - distance(state.drone, b));
      ordered.push(...clusterVictims);
    }
    if (ordered.length) return ordered[0];
  }

  return remaining.sort((a, b) =>
    distance(state.drone, a) - distance(state.drone, b))[0];
}

function actionFromRoute(route) {
  if (!route || route.length < 2) return null;
  const next = route[1];
  if (next.z < state.drone.z) return 0;
  if (next.z > state.drone.z) return 1;
  if (next.x < state.drone.x) return 2;
  if (next.x > state.drone.x) return 3;
  return null;
}

function runOneStep() {
  if (!state.map || !state.drone) return false;
  if (state.drone.battery <= 0 ||
      state.map.victims.every((victim) => victim.rescued)) {
    scene.pauseAnimation();
    return false;
  }

  const target = getNextVictim();
  if (!target) return false;
  if (state.drone.x === target.x && state.drone.z === target.z) {
    target.rescued = true;
    state.drone.rescued += 1;
    scene.renderMap(state.map);
    scene.setDrone(state.drone);
    dashboard.updateHUD(readHud());
    return true;
  }

  let action = null;
  let nodes = state.drone.steps;
  const started = typeof performance !== "undefined" ? performance.now() : 0;

  if (state.algorithm === "reactive") {
    action = reactiveStep(state.map, state.drone, target).action;
  } else if (state.algorithm === "bfs") {
    const result = bfs(state.map, state.drone, target);
    action = actionFromRoute(result.route);
    nodes = result.nodesExpanded;
  } else if (state.algorithm === "astar" || state.algorithm === "kmeans") {
    const result = astar(state.map, state.drone, target);
    action = actionFromRoute(result.route);
    nodes = result.nodesExpanded;
  } else if (state.algorithm === "knn" && state.knn) {
    action = state.knn.predict(state.drone.perceive(state.map, target));
  } else if (state.algorithm === "tree" && state.tree) {
    action = state.tree.predict(state.drone.perceive(state.map, target));
  } else if (state.algorithm === "mlp" && state.mlp) {
    try {
      action = state.mlp.predict(state.drone.perceive(state.map, target));
    } catch (error) {
      console.error(error);
      state.inferTime = typeof performance !== "undefined"
        ? performance.now() - started
        : 0;
      scene.pauseAnimation();
      dashboard.setModelStatus("error", "MLP no disponible · entrenamiento fallido");
      return false;
    }
  } else if (state.algorithm === "mlp") {
    scene.pauseAnimation();
    dashboard.setModelStatus("error", "MLP no disponible · selecciona otro modo");
    return false;
  }

  state.inferTime = typeof performance !== "undefined"
    ? performance.now() - started
    : 0;
  if (action === null || action === undefined) return false;
  const previous = state.drone.getPosition();
  state.lastAction = action;
  const rescueResult = state.drone.act(action, state.map);
  const current = state.drone.getPosition();
  state.lastMoved = current.x !== previous.x || current.z !== previous.z;
  state.lastRescued = rescueResult;
  scene.setDrone(state.drone);
  dashboard.updateHUD(readHud(nodes));
  return true;
}

function readHud(nodesOverride = null) {
  return {
    rescued: state.drone?.rescued ?? 0,
    battery: state.drone?.battery ?? 100,
    steps: nodesOverride ??
      (state.algorithm === "reactive" ? state.drone?.steps ?? 0 : state.drone?.steps ?? 0),
    time: state.inferTime,
  };
}

function setAlgorithm(name) {
  state.algorithm = name;
  scene.setAlgorithm(name, runOneStep);
  if (name === "mlp" && !state.mlp) {
    scene.pauseAnimation();
    dashboard.setModelStatus(
      "error",
      state.mlpStatus === "training" ? "Entrenando MLP..." :
        "MLP no disponible · selecciona otro modo",
    );
  }
  const label = document.getElementById("steps-label");
  if (label) label.textContent =
    name === "reactive" || name === "knn" || name === "tree" || name === "mlp"
      ? "Pasos"
      : "Nodos";
}

function resetMap(seed = state.seed) {
  state.seed = seed;
  state.map = MapGenerator.generate(seed);
  state.map.victims = state.map.victims.map((victim) => ({ ...victim, rescued: false }));
  state.drone = new DroneAgent({
    position: state.map.base,
    battery: 100,
  });
  state.kmeans = new KMeans(Number(document.getElementById("cluster-k")?.value ?? 3));
  state.kmeans.fit(state.map.victims, seed);
  scene.renderMap(state.map);
  scene.setDrone(state.drone);
  scene.renderClusters(
    state.kmeans.centroids.map((_, index) =>
      state.map.victims.filter((victim) =>
        state.kmeans.predict([victim.x, victim.z]) === index)),
    state.kmeans.centroids,
  );
  dashboard.setMap(state.map);
  dashboard.kmeans = state.kmeans;
  dashboard.updateKMeans(state.kmeans.k);
  dashboard.updateHUD({ rescued: 0, battery: 100, steps: 0, time: 0 });
}

async function initializeModels() {
  state.dataset = generateDataset(30, 1);
  [state.training, state.testSet] = trainTestSplit(state.dataset, 0.2, 42);
  const X = state.training.map((sample) => sample.state ?? sample.stateVector);
  const y = state.training.map((sample) => sample.action ?? sample.label);

  state.knn = new KNN(3);
  state.knn.fit(X, y);
  state.tree = new DecisionTree(6);
  state.tree.fit(X, y);
  state.kmeans = new KMeans(3);

  if (window.tf) {
    state.mlpStatus = "training";
    try {
      state.mlp = new MLPModel();
      await state.mlp.train(X, y, 10);
      state.mlpStatus = "ready";
    } catch (error) {
      console.error(error);
      state.mlp = null;
      state.mlpStatus = "error";
    }
  } else {
    state.mlpStatus = "error";
  }
}

const dashboard = new DashboardUI({
  knn: state.knn,
  tree: state.tree,
  kmeans: state.kmeans,
  testSet: state.testSet,
  scene,
  map: state.map,
  onAlgorithmChange: setAlgorithm,
  onStart: () => scene.startAnimation(),
  onPause: () => scene.pauseAnimation(),
  onNewMap: () => resetMap(state.seed + 997),
  onSpeedChange: (speed) => scene.setAnimationSpeed(speed),
  onBenchmark: runBenchmark,
});

async function runBenchmark() {
  dashboard.setBenchmarkProgress(0, "Preparando dataset...");
  resultsTable.setRunning(0, "");
  try {
    const benchmark = new Benchmark({ runs: 30 });
    const results = await benchmark.run({
      runs: 30,
      dataset: state.dataset,
      training: state.training,
      testSet: state.testSet,
      k: state.knn.k,
      maxDepth: state.tree.maxDepth,
      mlp: state.mlp,
      onProgress: (progress, text) => {
        dashboard.setBenchmarkProgress(progress, text);
        resultsTable.setRunning(progress, text);
      },
    });
    resultsTable.render(results);
    dashboard.setBenchmarkProgress(100, "Benchmark completado");
  } catch (error) {
    console.error(error);
    dashboard.setBenchmarkProgress(0, error.message);
  }
}

async function initialize() {
  resetMap(state.seed);
  setAlgorithm("reactive");
  dashboard.setupRevealAnimations();
  dashboard.setModelStatus("", "Entrenando modelos...");

  await initializeModels();
  dashboard.knn = state.knn;
  dashboard.tree = state.tree;
  dashboard.testSet = state.testSet;
  dashboard.setTrainingData(state.training);
  resetMap(state.seed);
  if (state.mlp) {
    dashboard.setModelStatus("ready", "Modelo KNN · Árbol · MLP entrenados");
  } else {
    dashboard.setModelStatus("error", "MLP no disponible · otros modelos listos");
  }
}

initialize();

window.__AERO_RESCUE__ = {
  getState: () => ({
    algorithm: state.algorithm,
    mlpStatus: state.mlpStatus,
    mlpReady: Boolean(state.mlp?.ready),
    mlpError: state.mlp?.lastError?.message ?? null,
    drone: state.drone ? {
      x: state.drone.x,
      z: state.drone.z,
      battery: state.drone.battery,
      rescued: state.drone.rescued,
      steps: state.drone.steps,
    } : null,
    lastAction: state.lastAction,
    lastMoved: state.lastMoved,
  }),
};
