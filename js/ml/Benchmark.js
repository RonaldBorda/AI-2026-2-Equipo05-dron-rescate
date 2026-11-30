import { MapGenerator } from "../core/MapGenerator.js";
import { astar, bfs, reactiveStep } from "../core/Pathfinding.js";
import { DroneAgent } from "../core/DroneAgent.js";
import {
  generateDataset,
  trainTestSplit,
  calculateAccuracy,
  calculateMacroF1,
} from "./DatasetBuilder.js";
import KNN from "./KNN.js";
import DecisionTree from "./DecisionTree.js";
import MLPModel from "./MLPModel.js";
import KMeans from "./KMeans.js";

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function standardDeviation(values) {
  if (!values.length) return 0;
  const average = mean(values);
  return Math.sqrt(values.reduce((sum, value) => sum + (value - average) ** 2, 0) /
    values.length);
}

export function formatMetric(values) {
  return `${mean(values).toFixed(2)} ± ${standardDeviation(values).toFixed(2)}`;
}

function distance(a, b) {
  return Math.abs(a.x - b.x) + Math.abs(a.z - b.z);
}

export function runNavigation(map, mode, model = null) {
  const drone = new DroneAgent({ x: map.base.x, z: map.base.z });
  const victims = map.victims.map((victim) => ({ ...victim }));
  let nodes = 0;
  const started = typeof performance !== "undefined" ? performance.now() : 0;

  for (let turn = 0; turn < 1000 && drone.battery > 0 && victims.some((item) => !item.rescued); turn += 1) {
    let remaining = victims.filter((victim) => !victim.rescued);
    if (mode === "kmeans" && model?.priority) {
      const rankedClusters = model.priority(drone);
      remaining = [];
      for (const rankedCluster of rankedClusters) {
        const clusterVictims = [];
        for (const victim of victims) {
          if (!victim.rescued &&
              model.predict([victim.x, victim.z]) === rankedCluster.cluster) {
            clusterVictims.push(victim);
          }
        }
        clusterVictims.sort((a, b) => distance(drone, a) - distance(drone, b));
        remaining.push(...clusterVictims);
      }
    } else {
      remaining.sort((a, b) => distance(drone, a) - distance(drone, b));
    }
    const target = remaining[0];
    if (!target) break;
    if (drone.x === target.x && drone.z === target.z) {
      target.rescued = true;
      drone.rescued += 1;
      continue;
    }

    let action;
    if (mode === "reactive") {
      action = reactiveStep(map, drone, target).action;
    } else if (mode === "bfs") {
      const result = bfs(map, drone, target);
      nodes += result.nodesExpanded;
      action = result.route.length > 1
        ? (result.route[1].z < drone.z ? 0 : result.route[1].z > drone.z ? 1 :
           result.route[1].x < drone.x ? 2 : 3)
        : null;
    } else if (mode === "astar" || mode === "kmeans") {
      const result = astar(map, drone, target);
      nodes += result.nodesExpanded;
      action = result.route.length > 1
        ? (result.route[1].z < drone.z ? 0 : result.route[1].z > drone.z ? 1 :
           result.route[1].x < drone.x ? 2 : 3)
        : null;
    } else if (model) {
      const state = drone.perceive(map, target);
      action = model.predict(state);
    }
    if (action === null || action === undefined) break;
    drone.act(action, { ...map, victims });
  }

  const elapsed = typeof performance !== "undefined" ? performance.now() - started : 0;
  return {
    rescued: drone.rescued,
    battery: drone.battery,
    nodes: nodes || drone.steps,
    time: elapsed,
  };
}

export class Benchmark {
  constructor(options = {}) {
    this.runs = options.runs ?? 30;
  }

  /** Ejecuta las siete variantes en corridas estocásticas controladas. */
  async run(options = {}) {
    const runs = options.runs ?? this.runs;
    const onProgress = typeof options.onProgress === "function"
      ? options.onProgress
      : () => {};
    onProgress(0, "Preparando dataset");
    const providedDataset = options.dataset;
    const dataset = Array.isArray(providedDataset) && providedDataset.length > 0
      ? providedDataset
      : generateDataset(30);
    let training;
    let testSet;
    if (options.testSet) {
      testSet = options.testSet;
      const testKeys = new Set(testSet.map((sample) =>
        `${(sample.state ?? sample.stateVector).join(",")}|${sample.action ?? sample.label}`));
      training = (options.training ?? dataset).filter((sample) => {
        const state = sample.state ?? sample.stateVector;
        const key = `${state.join(",")}|${sample.action ?? sample.label}`;
        return !testKeys.has(key);
      });
    } else {
      [training, testSet] = trainTestSplit(options.training ?? dataset, 0.2, 42);
    }
    if (!training.length || !testSet.length) {
      throw new RangeError("Se requieren datos de entrenamiento y prueba no vacíos");
    }
    const X = training.map((sample) => sample.state ?? sample.stateVector);
    const y = training.map((sample) => sample.action ?? sample.label);

    const knn = new KNN(options.k ?? 3);
    knn.fit(X, y);
    const tree = new DecisionTree(options.maxDepth ?? 6);
    tree.fit(X, y);

    let mlp = options.mlp ?? null;
    let mlpMetrics = null;
    if (!mlp && typeof window !== "undefined" && window.tf) {
      mlp = new MLPModel();
      await mlp.train(X, y, options.epochs ?? 10);
    } else if (!mlp) {
      throw new Error("MLP no disponible: configure window.tf o inyecte options.mlp");
    }

    const testX = testSet.map((sample) => sample.state ?? sample.stateVector);
    const testY = testSet.map((sample) => sample.action ?? sample.label);
    mlpMetrics = {
      accuracy: calculateAccuracy(testY, testX.map((state) => mlp.predict(state))),
      f1: calculateMacroF1(testY, testX.map((state) => mlp.predict(state))),
    };

    const modes = ["reactive", "bfs", "astar", "knn", "tree", "mlp", "kmeans"];
    const results = {};
    let completedRuns = 0;
    for (const mode of modes) {
      const rescued = [];
      const battery = [];
      const nodes = [];
      const time = [];
      const silhouettes = [];
      for (let run = 0; run < runs; run += 1) {
        const map = MapGenerator.generate(run + 1);
        let model = null;
        if (mode === "knn") model = knn;
        if (mode === "tree") model = tree;
        if (mode === "mlp") model = mlp;
        if (mode === "kmeans") {
          const kMeans = new KMeans(Math.min(4, Math.max(2, map.victims.length)));
          kMeans.fit(map.victims, run + 1);
          silhouettes.push(kMeans.calculateSilhouette(map.victims));
          model = kMeans;
        }
        const result = runNavigation(map, mode === "kmeans" ? "kmeans" : mode, model);
        rescued.push(result.rescued);
        battery.push(result.battery);
        nodes.push(result.nodes);
        time.push(result.time);
        completedRuns += 1;
        onProgress(
          Math.round((completedRuns / (runs * modes.length)) * 100),
          `Evaluando ${mode} · corrida ${run + 1}/${runs}`,
        );
      }
      results[mode] = {
        victimsRescued: formatMetric(rescued),
        batteryRemaining: formatMetric(battery),
        nodesExpandedOrSteps: formatMetric(nodes),
        timeMs: formatMetric(time),
      };
      if (mode === "kmeans" && silhouettes.length > 0) {
        results[mode].silhouette = formatMetric(silhouettes);
      }
    }

    results.knn.accuracy = calculateAccuracy(testY, testX.map((state) => knn.predict(state)));
    results.knn.macroF1 = calculateMacroF1(testY, testX.map((state) => knn.predict(state)));
    results.tree.accuracy = calculateAccuracy(testY, testX.map((state) => tree.predict(state)));
    results.tree.macroF1 = calculateMacroF1(testY, testX.map((state) => tree.predict(state)));
    results.mlp.accuracy = mlpMetrics.accuracy;
    results.mlp.macroF1 = mlpMetrics.f1;
    onProgress(100, "Benchmark completado");
    return results;
  }

  async benchmark(options) {
    return this.run(options);
  }
}

export async function runBenchmark(options = {}) {
  return new Benchmark(options).run(options);
}

export default Benchmark;
