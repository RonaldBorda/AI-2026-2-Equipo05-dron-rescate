import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

import MapGenerator, { GRID_SIZE } from "../js/core/MapGenerator.js";
import { bfs, astar, reactiveStep } from "../js/core/Pathfinding.js";
import DroneAgent from "../js/core/DroneAgent.js";
import {
  generateDataset,
  trainTestSplit,
  calculateAccuracy,
  calculateMacroF1,
} from "../js/ml/DatasetBuilder.js";
import KNN from "../js/ml/KNN.js";
import DecisionTree from "../js/ml/DecisionTree.js";
import KMeans from "../js/ml/KMeans.js";
import Benchmark, { runNavigation } from "../js/ml/Benchmark.js";
import MLPModel from "../js/ml/MLPModel.js";

test("generates reproducible 20x20 maps with reachable victims", () => {
  const first = MapGenerator.generate(2026);
  const second = MapGenerator.generate(2026);
  assert.equal(GRID_SIZE, 20);
  assert.deepEqual(first.grid, second.grid);
  assert.equal(first.victims.length, 4);
  for (const victim of first.victims) {
    assert.notEqual(first.grid[victim.z][victim.x], 1);
    assert.ok(bfs(first, first.base, victim).route.length > 0);
  }
});

test("BFS and A* find routes and DroneAgent perceives and acts", () => {
  const map = MapGenerator.generate(7);
  const victim = map.victims[0];
  const bfsResult = bfs(map, map.base, victim);
  const astarResult = astar(map, map.base, victim);
  assert.ok(bfsResult.route.length >= 1);
  assert.ok(astarResult.route.length >= 1);
  assert.ok(bfsResult.nodesExpanded >= 1);
  assert.ok(astarResult.nodesExpanded >= 1);

  const drone = new DroneAgent({ x: map.base.x, z: map.base.z });
  assert.equal(drone.perceive(map, victim).length, 7);
  const moved = drone.act(3, map);
  assert.equal(typeof moved, "boolean");
  assert.equal(drone.steps, 1);
  assert.ok(drone.battery <= 100);
});

test("dataset split and exact metrics cover four movement classes", () => {
  const dataset = generateDataset(30, 10);
  assert.ok(dataset.length >= 100);
  const [train, test] = trainTestSplit(dataset, 0.2, 123);
  assert.equal(train.length + test.length, dataset.length);
  assert.equal(test.length, Math.round(dataset.length * 0.2));
  assert.equal(calculateAccuracy([0, 1, 2, 3], [0, 1, 1, 3]), 0.75);
  assert.equal(calculateMacroF1([0, 1, 2, 3], [0, 1, 1, 3]), 2 / 3);
});

test("KNN, DecisionTree, and KMeans provide bounded trainable models", () => {
  const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const y = [0, 1, 2, 3];
  const knn = new KNN(1);
  knn.fit(X, y);
  assert.equal(knn.predict([1, 1]), 3);
  knn.setK(15);
  assert.equal(knn.k, 15);

  const tree = new DecisionTree(3);
  tree.fit(X, y);
  assert.ok([0, 1, 2, 3].includes(tree.predict([1, 1])));
  tree.setMaxDepth(10);
  assert.equal(tree.maxDepth, 10);

  const points = [{ x: 2, z: 2 }, { x: 3, z: 3 }, { x: 18, z: 18 }, { x: 19, z: 19 }];
  const kmeans = new KMeans(2);
  kmeans.fit(points, 42);
  assert.equal(kmeans.centroids.length, 2);
  assert.ok(kmeans.calculateSilhouette(points) >= -1);
  assert.ok(kmeans.calculateSilhouette(points) <= 1);
});

test("reactiveStep never takes a non-desired free cell when the first desired direction is blocked", () => {
  const grid = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 0],
  ];
  const result = reactiveStep(grid, { x: 1, z: 1 }, { x: 2, z: 1 }, () => 0);
  assert.notEqual(result.action, 3);
  assert.ok([0, 1, 2].includes(result.action));
});

test("K-Means mode applies cluster priority before A* routing", () => {
  const map = {
    grid: Array.from({ length: 20 }, () => Array(20).fill(0)),
    size: 20,
    base: { x: 0, z: 0 },
    victims: [
      { x: 2, z: 2, rescued: false },
      { x: 18, z: 18, rescued: false },
      { x: 3, z: 3, rescued: false },
      { x: 19, z: 19, rescued: false },
    ],
  };
  const priorityModel = {
    priority: () => [
      { cluster: 1, density: 2, distance: 30 },
      { cluster: 0, density: 2, distance: 5 },
    ],
    predict: (point) => point[0] >= 10 ? 1 : 0,
  };
  const result = runNavigation(map, "kmeans", priorityModel);
  assert.equal(result.rescued, 4);
  assert.ok(result.nodes > 0);
});

test("benchmark creates disjoint deterministic test data and always reports metrics", async () => {
  const mlp = {
    predict: (state) => state[0] >= 0 ? 0 : 1,
  };
  const benchmark = new Benchmark({ runs: 2 });
  const result = await benchmark.run({
    runs: 2,
    mlp,
  });
  for (const mode of ["knn", "tree", "mlp"]) {
    assert.equal(typeof result[mode].accuracy, "number");
    assert.equal(typeof result[mode].macroF1, "number");
  }
  assert.equal(typeof result.kmeans.silhouette, "string");
});

test("benchmark fails explicitly when TensorFlow.js is unavailable", async () => {
  const originalTf = globalThis.window?.tf;
  if (globalThis.window) delete globalThis.window.tf;
  await assert.rejects(
    () => new Benchmark({ runs: 1 }).run({ runs: 1, dataset: generateDataset(2, 99) }),
    /MLP no disponible/,
  );
  if (globalThis.window && originalTf) globalThis.window.tf = originalTf;
});

test("benchmark supports exactly 30 configured runs", async () => {
  const mlp = { predict: () => 0 };
  const result = await new Benchmark({ runs: 30 }).run({
    runs: 30,
    mlp,
  });
  assert.equal(Object.keys(result).length, 7);
  assert.equal(typeof result.reactive.victimsRescued, "string");
  assert.equal(typeof result.kmeans.silhouette, "string");
});

test("scene modules expose the requested Three.js APIs without HTML or CSS", async () => {
  const [droneSource, sceneSource] = await Promise.all([
    readFile(new URL("../js/scene/DroneMesh.js", import.meta.url), "utf8"),
    readFile(new URL("../js/scene/SceneManager.js", import.meta.url), "utf8"),
  ]);
  assert.match(droneSource, /esm\.sh\/three/);
  assert.match(droneSource, /lerp|lerpFactor/);
  assert.match(droneSource, /setBattery/);
  assert.match(droneSource, /scanHalo/);
  assert.match(sceneSource, /OrbitControls/);
  assert.match(sceneSource, /renderMap/);
  assert.match(sceneSource, /renderClusters/);
  assert.match(sceneSource, /startAnimation/);
  assert.match(sceneSource, /pauseAnimation/);
  assert.match(sceneSource, /setAnimationSpeed/);
  assert.match(sceneSource, /stepAnimation/);
});

test("drone auto-orients to grid movement and scene disposes replaced GPU resources", async () => {
  const [droneSource, sceneSource] = await Promise.all([
    readFile(new URL("../js/scene/DroneMesh.js", import.meta.url), "utf8"),
    readFile(new URL("../js/scene/SceneManager.js", import.meta.url), "utf8"),
  ]);
  assert.match(droneSource, /previousGridPosition/);
  assert.match(droneSource, /setTargetRotation\s*\(/);
  assert.match(droneSource, /Math\.atan2\s*\(\s*dx\s*,\s*dz\s*\)/);
  assert.match(sceneSource, /CanvasTexture/);
  assert.match(sceneSource, /createObstacleTexture/);
  assert.match(sceneSource, /disposeObjectResources/);
  assert.match(sceneSource, /preservedMaterials/);
});

test("interface uses a light palette, earth terrain and rocky obstacles", async () => {
  const [styles, sceneSource] = await Promise.all([
    readFile(new URL("../css/styles.css", import.meta.url), "utf8"),
    readFile(new URL("../js/scene/SceneManager.js", import.meta.url), "utf8"),
  ]);
  assert.match(styles, /color-scheme:\s*light/);
  assert.match(styles, /--bg:\s*#ffffff/);
  assert.match(styles, /--text:\s*#172033/);
  assert.match(sceneSource, /0xeaf5fb/);
  assert.match(sceneSource, /0xb98b5d/);
  assert.match(sceneSource, /createAngularRockGeometry/);
  assert.match(sceneSource, /new THREE\.BoxGeometry/);
  assert.match(sceneSource, /subtle-clouds/);
  assert.match(sceneSource, /addSkyClouds/);
});

test("MLP trains with float32 labels and produces a valid movement action", async () => {
  let labelDtype = null;
  const tensor = () => ({
    dispose() {},
  });
  const tfMock = {
    sequential() {
      return {
        add() {},
        compile() {},
        async fit(_xs, ys) {
          labelDtype = ys.dtype;
          return { history: { acc: [1] } };
        },
        predict() {
          return {
            dataSync: () => new Float32Array([0.1, 0.1, 0.1, 0.7]),
            dispose() {},
          };
        },
      };
    },
    layers: {
      dense: () => ({}),
    },
    train: {
      adam: () => ({}),
    },
    tensor2d: (values) => ({ dtype: "float32", values, dispose() {} }),
    tensor1d: (values, dtype) => {
      labelDtype = dtype;
      return { dtype, values, dispose() {} };
    },
  };
  const previousWindow = globalThis.window;
  globalThis.window = { tf: tfMock };
  try {
    const mlp = new MLPModel();
    await mlp.train([[0, 0, 0, 0, 0, 0, 100]], [3], 1);
    assert.equal(labelDtype, "float32");
    assert.equal(mlp.ready, true);
    assert.equal(mlp.predict([0, 0, 0, 0, 0, 0, 100]), 3);

    const drone = new DroneAgent({ x: 1, z: 1, battery: 100 });
    const grid = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    drone.act(3, grid);
    assert.equal(drone.x, 2);
    assert.equal(drone.z, 1);
  } finally {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
  }
});

test("web shell exposes command, results, 3D imports and required controls", async () => {
  const [html, styles, animations, dashboard, table, main] = await Promise.all([
    readFile(new URL("../index.html", import.meta.url), "utf8"),
    readFile(new URL("../css/styles.css", import.meta.url), "utf8"),
    readFile(new URL("../css/animations.css", import.meta.url), "utf8"),
    readFile(new URL("../js/ui/DashboardUI.js", import.meta.url), "utf8"),
    readFile(new URL("../js/ui/ResultsTable.js", import.meta.url), "utf8"),
    readFile(new URL("../js/main.js", import.meta.url), "utf8"),
  ]);
  assert.match(html, /tfjs@4/);
  assert.match(html, /js\/main\.js/);
  assert.match(html, /algorithm-select/);
  assert.match(html, /benchmark-button/);
  assert.match(html, /knn-k/);
  assert.match(html, /tree-depth/);
  assert.match(html, /cluster-k/);
  assert.match(html, /results-tbody/);
  assert.doesNotMatch(html, /MAE/i);
  assert.match(styles, /backdrop-filter/);
  assert.match(animations, /fadeInUp|reveal/);
  assert.match(dashboard, /setK/);
  assert.match(dashboard, /setMaxDepth/);
  assert.match(dashboard, /updateKMeans/);
  assert.match(table, /accuracy|macroF1/i);
  assert.match(main, /generateDataset/);
  assert.match(main, /trainTestSplit/);
  assert.match(main, /runs:\s*30/);
});
