/**
 * Árbol CART para clasificación en cuatro acciones.
 * Usa índice de Gini y profundidad máxima configurable.
 */
export class DecisionTree {
  constructor(maxDepth = 6, { balanceClasses = true, minSamplesLeaf = 1 } = {}) {
    this.maxDepth = this.validateDepth(maxDepth);
    this.balanceClasses = balanceClasses;
    this.minSamplesLeaf = minSamplesLeaf;
    this.classWeights = [1, 1, 1, 1];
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

  // Conteo ponderado por clase
  weightedCounts(labels) {
    const counts = [0, 0, 0, 0];
    for (const label of labels) counts[label] += this.classWeights[label];
    return counts;
  }

  gini(labels) {
    if (labels.length === 0) return 0;
    const counts = this.weightedCounts(labels);
    const total = counts.reduce((a, b) => a + b, 0);
    if (total === 0) return 0;
    let impurity = 1;
    for (const count of counts) impurity -= (count / total) ** 2;
    return impurity;
  }

  majority(labels) {
    const counts = this.weightedCounts(labels);
    return counts.indexOf(Math.max(...counts));
  }

  fit(X, y) {
    if (X.length !== y.length) throw new RangeError("X y y deben tener la misma longitud");
    if (X.length === 0) throw new RangeError("No hay datos de entrenamiento");

    // Pesos inversos a la frecuencia para que las acciones raras (giros) cuenten
    this.classWeights = [1, 1, 1, 1];
    if (this.balanceClasses) {
      const raw = [0, 0, 0, 0];
      for (const label of y) raw[label] += 1;
      const present = raw.filter((c) => c > 0).length;
      this.classWeights = raw.map((c) => (c > 0 ? y.length / (present * c) : 0));
    }

    this.root = this.build(X, y, 0);
  }

  train(X, y) {
    this.fit(X, y);
  }

  build(X, y, depth) {
    const node = { label: this.majority(y), samples: y.length };
    if (depth >= this.maxDepth || new Set(y).size === 1) return node;

    const parentImpurity = this.gini(y);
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
        if (left.length < this.minSamplesLeaf || right.length < this.minSamplesLeaf) continue;

        const impurity =
          (leftLabels.length * this.gini(leftLabels) +
            rightLabels.length * this.gini(rightLabels)) / y.length;

        // CORRECCIÓN: antes se comparaba con best.impurity, que no existía
        if (!best || impurity < best.impurity) {
          best = { dimension, threshold, impurity, left, right, leftLabels, rightLabels };
        }
      }
    }

    // Solo se detiene si el mejor corte realmente empeora el Gini
    if (!best || best.impurity > parentImpurity) return node;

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

  // Para depurar: muestra el árbol en consola
  describe(featureNames = [], actionNames = ["0", "1", "2", "3"]) {
    const lines = [];
    const walk = (node, indent) => {
      if (node.dimension === undefined) {
        lines.push(`${indent}→ ${actionNames[node.label]} (${node.samples} muestras)`);
        return;
      }
      const name = featureNames[node.dimension] ?? `x[${node.dimension}]`;
      lines.push(`${indent}si ${name} <= ${node.threshold.toFixed(2)}:`);
      walk(node.left, indent + "  ");
      lines.push(`${indent}si no:`);
      walk(node.right, indent + "  ");
    };
    if (this.root) walk(this.root, "");
    return lines.join("\n");
  }
}

export default DecisionTree;
