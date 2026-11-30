/**
 * Agrupa coordenadas (x, z) de víctimas mediante K-Means puro en JS.
 */
export class KMeans {
  constructor(k = 3) {
    this.k = this.validateK(k);
    this.centroids = [];
  }

  validateK(k) {
    const value = Math.round(Number(k));
    if (!Number.isFinite(value) || value < 2 || value > 6) {
      throw new RangeError("K debe estar entre 2 y 6");
    }
    return value;
  }

  setK(k) {
    this.k = this.validateK(k);
  }

  distance(a, b) {
    return Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2);
  }

  fit(points, seed = 42) {
    if (!points.length) throw new RangeError("Se requiere al menos una víctima");
    if (points.length < this.k) {
      this.effectiveK = points.length;
    } else {
      this.effectiveK = this.k;
    }
    if (this.effectiveK < 2) this.effectiveK = 1;
    let state = seed >>> 0;
    const random = () => {
      state = (state + 0x6d2b79f5) >>> 0;
      let value = state;
      value = Math.imul(value ^ (value >>> 15), value | 1);
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
    const coordinates = points.map((point) => [point.x ?? point[0], point.z ?? point[1]]);
    const chosen = [];
    while (chosen.length < this.effectiveK) {
      const index = Math.floor(random() * coordinates.length);
      if (!chosen.includes(index)) chosen.push(index);
    }
    this.centroids = chosen.map((index) => [...coordinates[index]]);

    for (let iteration = 0; iteration < 100; iteration += 1) {
      const clusters = Array.from({ length: this.effectiveK }, () => []);
      for (const point of coordinates) {
        let nearest = 0;
        let nearestDistance = Infinity;
        for (let index = 0; index < this.centroids.length; index += 1) {
          const distance = this.distance(point, this.centroids[index]);
          if (distance < nearestDistance) {
            nearestDistance = distance;
            nearest = index;
          }
        }
        clusters[nearest].push(point);
      }
      const next = clusters.map((cluster, index) =>
        cluster.length
          ? [cluster.reduce((sum, point) => sum + point[0], 0) / cluster.length,
             cluster.reduce((sum, point) => sum + point[1], 0) / cluster.length]
          : [...this.centroids[index]]);
      const moved = next.some((point, index) => this.distance(point, this.centroids[index]) > 1e-8);
      this.centroids = next;
      if (!moved) break;
    }
    this.labels = coordinates.map((point) => this.predict(point));
    return this;
  }

  predict(point) {
    const coordinates = Array.isArray(point) ? point : [point.x, point.z];
    let nearest = 0;
    let nearestDistance = Infinity;
    const clusterCount = this.effectiveK ?? this.centroids.length;
    for (let index = 0; index < clusterCount; index += 1) {
      const distance = this.distance(coordinates, this.centroids[index]);
      if (distance < nearestDistance) {
        nearestDistance = distance;
        nearest = index;
      }
    }
    return nearest;
  }

  /** Prioriza primero los clústeres densos y después los cercanos al dron. */
  priority(origin = { x: 0, z: 0 }) {
    const clusterCount = this.effectiveK ?? this.k;
    const clusters = Array.from({ length: clusterCount }, () => []);
    for (let index = 0; index < this.labels?.length; index += 1) {
      clusters[this.labels[index]].push(index);
    }
    return this.centroids
      .map((centroid, clusterIndex) => ({
        cluster: clusterIndex,
        centroid: { x: centroid[0], z: centroid[1] },
        density: clusters[clusterIndex].length,
        distance: this.distance([origin.x, origin.z], centroid),
      }))
      .sort((a, b) => b.density - a.density || a.distance - b.distance);
  }

  calculateSilhouette(points) {
    const coordinates = points.map((point) => [point.x ?? point[0], point.z ?? point[1]]);
    const clusterCount = this.effectiveK ?? this.k;
    if (coordinates.length < 2 || clusterCount < 2 || clusterCount >= coordinates.length) return 0;
    const labels = coordinates.map((point) => this.predict(point));
    const silhouettes = coordinates.map((point, index) => {
      const own = labels[index];
      const ownPoints = coordinates.filter((_, otherIndex) =>
        otherIndex !== index && labels[otherIndex] === own);
      if (ownPoints.length === 0) return 0;
      const a = ownPoints.reduce((sum, other) => sum + this.distance(point, other), 0) /
        ownPoints.length;
      let b = Infinity;
      for (let cluster = 0; cluster < clusterCount; cluster += 1) {
        if (cluster === own) continue;
        const others = coordinates.filter((_, otherIndex) =>
          otherIndex !== index && labels[otherIndex] === cluster);
        if (others.length === 0) continue;
        const mean = others.reduce((sum, other) => sum + this.distance(point, other), 0) /
          others.length;
        b = Math.min(b, mean);
      }
      if (!Number.isFinite(b)) return 0;
      return (b - a) / Math.max(a, b);
    });
    return silhouettes.reduce((sum, value) => sum + value, 0) / silhouettes.length;
  }
}

export function calculateSilhouette(points, centroids, labels) {
  if (!points.length) return 0;
  const k = new Set(labels).size;
  const model = new KMeans(k);
  model.centroids = centroids.map((point) =>
    Array.isArray(point) ? point : [point.x, point.z]);
  model.labels = labels;
  return model.calculateSilhouette(points);
}

export default KMeans;
