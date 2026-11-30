import test from "node:test";
import assert from "node:assert/strict";

import MapGenerator, { GRID_SIZE } from "../js/core/MapGenerator.js";
import { bfs, astar } from "../js/core/Pathfinding.js";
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
