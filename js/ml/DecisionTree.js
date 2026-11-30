/**
 * Árbol CART sencillo para clasificación en las cuatro acciones.
 * Usa índice de Gini y profundidad máxima configurable.
 */
export class DecisionTree {
  constructor(maxDepth = 6) {
    this.maxDepth = this.validateDepth(maxDepth);
    this.root = null;
  }

  validateDepth(value) {
    const depth = Math.round(Number(value));
    if (!Number.isFinite(depth) || depth < 1 || depth > 10) {
      throw new RangeError("maxDepth debe estar entre 1 y 10");
    }
    return depth;
  }

  setMaxDepth(value) {
    this.maxDepth = this.validateDepth(value);
  }

  gini(labels) {
    if (labels.length === 0) return 0;
    const counts = [0, 0, 0, 0];
    for (const label of labels) counts[label] = (counts[label] ?? 0) + 1;
    let impurity = 1;
    for (const count of counts) impurity -= (count / labels.length) ** 2;
    return impurity;
  }

  majority(labels) {
    const counts = [0, 0, 0, 0];
    for (const label of labels) counts[label] = (counts[label] ?? 0) + 1;
    return counts.indexOf(Math.max(...counts));
  }

  fit(X, y) {
    if (X.length !== y.length) throw new RangeError("X y y deben tener la misma longitud");
    this.root = this.build(X, y, 0);
  }

  train(X, y) {
    this.fit(X, y);
  }

  build(X, y, depth) {
    const node = { label: this.majority(y) };
    if (depth >= this.maxDepth || new Set(y).size === 1) return node;
    let best = null;
    for (let dimension = 0; dimension < (X[0]?.length ?? 0); dimension += 1) {
      const thresholds = [...new Set(X.map((row) => row[dimension]))].sort((a, b) => a - b);
      for (let index = 1; index < thresholds.length; index += 1) {
        const threshold = (thresholds[index - 1] + thresholds[index]) / 2;
        const left = [];
        const right = [];
        const leftLabels = [];
        const rightLabels = [];
        X.forEach((row, rowIndex) => {
          if (row[dimension] <= threshold) {
            left.push(row);
            leftLabels.push(y[rowIndex]);
          } else {
            right.push(row);
            rightLabels.push(y[rowIndex]);
          }
        });
        if (left.length === 0 || right.length === 0) continue;
        const weighted = (leftLabels.length * this.gini(leftLabels) +
          rightLabels.length * this.gini(rightLabels)) / y.length;
        if (!best || weighted < best.impurity) {
          best = { dimension, threshold, weighted, left, right, leftLabels, rightLabels };
        }
      }
    }
    if (!best || best.weighted >= this.gini(y)) return node;
    node.dimension = best.dimension;
    node.threshold = best.threshold;
    node.left = this.build(best.left, best.leftLabels, depth + 1);
    node.right = this.build(best.right, best.rightLabels, depth + 1);
    return node;
  }

  predict(state) {
    let node = this.root;
    if (!node) throw new Error("El árbol aún no ha sido entrenado");
    while (node.dimension !== undefined) {
      node = state[node.dimension] <= node.threshold ? node.left : node.right;
    }
    return node.label;
  }

  predictBatch(states) {
    return states.map((state) => this.predict(state));
  }
}

export default DecisionTree;
