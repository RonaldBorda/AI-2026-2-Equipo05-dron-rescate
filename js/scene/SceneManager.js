import * as THREE from "https://esm.sh/three@0.160.0";
import { OrbitControls } from "https://esm.sh/three@0.160.0/examples/jsm/controls/OrbitControls.js";
import DroneMesh from "./DroneMesh.js";

const CLUSTER_COLORS = [
  0x38bdf8, 0xa78bfa, 0x34d399, 0xfb7185, 0xf59e0b, 0x22d3ee,
];

/**
 * Gestiona la escena Three.js, los objetos del mapa y la animación headless-visible.
 */
export class SceneManager {
  constructor(container, options = {}) {
    if (!container) throw new RangeError("Se requiere un contenedor para la escena 3D");
    this.container = container;
    this.mapSize = options.mapSize ?? 20;
    this.cellSize = options.cellSize ?? 1;
    this.running = false;
    this.animationSpeed = options.animationSpeed ?? 1;
    this.selectedAlgorithm = options.algorithm ?? null;
    this.stepCallback = null;
    this.accumulator = 0;
    this.stepInterval = 0.45;
    this.clock = new THREE.Clock();
    this.mapGroup = new THREE.Group();
    this.clusterGroup = new THREE.Group();
    this.drone = null;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(options.background ?? 0xeaf5fb);
    this.scene.fog = new THREE.FogExp2(options.background ?? 0xeaf5fb, 0.004);
    this.cloudGroup = new THREE.Group();
    this.cloudGroup.name = "subtle-clouds";
    this.scene.add(this.cloudGroup);
    this.addSkyClouds();

    this.camera = new THREE.PerspectiveCamera(
      45,
      this.getAspect(),
      0.1,
      200,
    );
    this.camera.position.set(18, 22, 24);
    this.camera.lookAt(0, 0, 0);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.target.set(0, 0, 0);
    this.controls.maxPolarAngle = Math.PI * 0.48;
    this.controls.update();

    this.addLighting();
    this.addGround();
    this.scene.add(this.mapGroup);
    this.scene.add(this.clusterGroup);
    this.bindResize();
    this.animate();
  }

  getAspect() {
    const width = this.container.clientWidth || 800;
    const height = this.container.clientHeight || 600;
    return width / height;
  }

  addLighting() {
    const ambient = new THREE.HemisphereLight(0xffffff, 0xc7a56a, 2.1);
    this.scene.add(ambient);
    const directional = new THREE.DirectionalLight(0xffffff, 2.4);
    directional.position.set(10, 28, 12);
    directional.castShadow = true;
    directional.shadow.mapSize.set(2048, 2048);
    directional.shadow.camera.left = -16;
    directional.shadow.camera.right = 16;
    directional.shadow.camera.top = 16;
    directional.shadow.camera.bottom = -16;
    this.scene.add(directional);
  }

  /** Añade nubes blancas tenues y no interactivas sobre el horizonte. */
  addSkyClouds() {
    const cloudMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    const cloudPositions = [
      [-14, 13, -10, 1.1],
      [2, 16, -16, 0.82],
      [14, 12, -8, 1.25],
      [-18, 17, 8, 0.68],
      [18, 18, 10, 0.9],
    ];
    for (let cloudIndex = 0; cloudIndex < cloudPositions.length; cloudIndex += 1) {
      const [x, y, z, scale] = cloudPositions[cloudIndex];
      const cloud = new THREE.Group();
      for (let puffIndex = 0; puffIndex < 4; puffIndex += 1) {
        const puff = new THREE.Mesh(
          new THREE.SphereGeometry(1.35 + puffIndex * 0.08, 12, 8),
          cloudMaterial,
        );
        puff.scale.set(1.45, 0.42, 0.72);
        puff.position.set(puffIndex * 1.35 - 2, (puffIndex % 2) * 0.16, 0);
        cloud.add(puff);
      }
      cloud.position.set(x, y, z);
      cloud.scale.setScalar(scale);
      cloud.userData.speed = 0.018 + cloudIndex * 0.004;
      this.cloudGroup.add(cloud);
    }
  }

  addGround() {
    const size = this.mapSize * this.cellSize;
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(size, size),
      new THREE.MeshStandardMaterial({
        color: 0xb98b5d,
        metalness: 0.02,
        roughness: 0.94,
      }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    floor.position.y = -0.02;
    this.scene.add(floor);

    const grid = new THREE.GridHelper(size, this.mapSize, 0x8a6847, 0xd8c09a);
    grid.position.y = 0;
    grid.material.transparent = true;
    grid.material.opacity = 0.48;
    this.scene.add(grid);
  }

  /** Genera una piedra rectangular irregular con aristas angulares. */
  createAngularRockGeometry(width, height, depth, seed) {
    const geometry = new THREE.BoxGeometry(width, height, depth, 2, 1, 2);
    const positions = geometry.attributes.position;
    let state = (seed + 17) * 1103515245 >>> 0;
    for (let index = 0; index < positions.count; index += 1) {
      state = (state * 1664525 + 1013904223) >>> 0;
      const xOffset = ((state % 100) / 100 - 0.5) * 0.12;
      state = (state * 1103515245 + 12345) >>> 0;
      const yOffset = ((state % 100) / 100 - 0.5) * 0.08;
      state = (state * 1664525 + 1013904223) >>> 0;
      const zOffset = ((state % 100) / 100 - 0.5) * 0.12;
      positions.setXYZ(
        index,
        positions.getX(index) + xOffset,
        positions.getY(index) + yOffset,
        positions.getZ(index) + zOffset,
      );
    }
    positions.needsUpdate = true;
    geometry.computeVertexNormals();
    const irregular = geometry.toNonIndexed();
    irregular.computeVertexNormals();
    geometry.dispose();
    return irregular;
  }

  gridToWorld(x, z) {
    const offset = (this.mapSize - 1) * this.cellSize / 2;
    return new THREE.Vector3(
      (x - offset / this.cellSize) * this.cellSize,
      0,
      (z - offset / this.cellSize) * this.cellSize,
    );
  }

  /** Construye el mapa 20x20, los escombros y las víctimas desde MapGenerator. */
  renderMap(map) {
    if (!map) throw new RangeError("Se requiere un mapa generado");
    while (this.mapGroup.children.length) {
      const child = this.mapGroup.children[0];
      this.mapGroup.remove(child);
      this.disposeObjectResources(child, new Set([this.obstacleMaterial].filter(Boolean)));
    }

    const size = map.size ?? map.width ?? this.mapSize;
    const obstacles = map.obstacles?.length
      ? map.obstacles
      : this.extractObstacles(map);
    if (!obstacles.length && this.obstacleMaterial) {
      this.obstacleMaterial.dispose();
      if (this.obstacleTexture) this.obstacleTexture.dispose();
      this.obstacleMaterial = null;
      this.obstacleTexture = null;
    }
    if (obstacles.length && !this.obstacleMaterial) {
      this.obstacleTexture = this.createObstacleTexture();
      this.obstacleMaterial = new THREE.MeshStandardMaterial({
        color: 0x777977,
        map: this.obstacleTexture,
        bumpMap: this.obstacleTexture,
        bumpScale: 0.16,
        roughness: 0.92,
        metalness: 0.04,
        flatShading: true,
      });
    }
    for (const obstacle of obstacles) {
      const position = this.gridToWorld(obstacle.x, obstacle.z);
      const width = 0.76 + ((obstacle.x * 5 + obstacle.z) % 4) * 0.08;
      const height = 0.64 + ((obstacle.z * 3 + obstacle.x) % 4) * 0.11;
      const depth = 0.68 + ((obstacle.x * 7 + obstacle.z) % 3) * 0.08;
      const rock = new THREE.Mesh(
        this.createAngularRockGeometry(width, height, depth, obstacle.x + obstacle.z),
        this.obstacleMaterial,
      );
      rock.position.set(position.x, height * 0.5, position.z);
      rock.rotation.set(
        obstacle.x * 0.11,
        obstacle.x * 0.13 + obstacle.z * 0.09,
        obstacle.z * 0.08,
      );
      rock.castShadow = true;
      rock.receiveShadow = true;
      this.mapGroup.add(rock);
    }

    for (const victim of map.victims ?? []) {
      this.addVictimBeacon(victim);
    }

    if (map.base) {
      const position = this.gridToWorld(map.base.x, map.base.z);
      const base = new THREE.Mesh(
        new THREE.CylinderGeometry(0.55, 0.55, 0.12, 32),
        new THREE.MeshStandardMaterial({
          color: 0x22d3ee,
          emissive: 0x0891b2,
          emissiveIntensity: 1.5,
        }),
      );
      base.position.set(position.x, 0.06, position.z);
      base.receiveShadow = true;
      base.name = "drone-base";
      this.mapGroup.add(base);
    }

    if (size !== this.mapSize) this.mapSize = size;
  }

  /** Crea una textura procedural ligera sin requerir archivos externos ni HTML/CSS. */
  createObstacleTexture() {
    if (typeof document === "undefined") return null;
    const canvas = document.createElement("canvas");
    canvas.width = 128;
    canvas.height = 128;
    const context = canvas.getContext("2d");
    if (!context) return null;
    context.fillStyle = "#777978";
    context.fillRect(0, 0, canvas.width, canvas.height);
    let state = 0x2f6b7a;
    for (let index = 0; index < 900; index += 1) {
      state = (state * 1664525 + 1013904223) >>> 0;
      const x = state % canvas.width;
      state = (state * 1103515245 + 12345) >>> 0;
      const y = state % canvas.height;
      const shade = 82 + (state % 70);
      context.fillStyle = `rgb(${shade + 16}, ${shade + 8}, ${shade})`;
      context.fillRect(x, y, 2 + (index % 3), 2 + (index % 2));
    }
    context.strokeStyle = "rgba(15,23,42,0.32)";
    context.lineWidth = 2;
    for (let line = 0; line < 128; line += 32) {
      context.beginPath();
      context.moveTo(line, 0);
      context.lineTo(128 - line, 128);
      context.stroke();
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(1, 1);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.needsUpdate = true;
    return texture;
  }

  /**
   * Libera geometrías y materiales privados al retirar objetos 3D.
   * Los materiales compartidos se conservan mientras siguen en uso.
   */
  disposeObjectResources(object, preservedMaterials = new Set()) {
    const disposedTextures = new Set();
    const visit = (node) => {
      if (node.geometry) node.geometry.dispose();
      const materials = node.material
        ? (Array.isArray(node.material) ? node.material : [node.material])
        : [];
      for (const material of materials) {
        if (!preservedMaterials.has(material)) {
          for (const value of Object.values(material)) {
            if (value?.isTexture && !disposedTextures.has(value)) {
              value.dispose();
              disposedTextures.add(value);
            }
          }
          material.dispose();
        }
      }
      for (const child of [...(node.children ?? [])]) visit(child);
    };
    visit(object);
  }

  extractObstacles(map) {
    if (!Array.isArray(map.grid)) return [];
    const obstacles = [];
    for (let z = 0; z < map.grid.length; z += 1) {
      for (let x = 0; x < map.grid[z].length; x += 1) {
        if (map.grid[z][x] === 1) obstacles.push({ x, z });
      }
    }
    return obstacles;
  }

  addVictimBeacon(victim) {
    const position = this.gridToWorld(victim.x, victim.z);
    const beacon = new THREE.Group();
    const material = new THREE.MeshStandardMaterial({
      color: victim.rescued ? 0x22c55e : 0xf43f5e,
      emissive: victim.rescued ? 0x16a34a : 0xbe123c,
      emissiveIntensity: 2,
    });
    const beaconMesh = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.28, 0),
      material,
    );
    beaconMesh.position.y = 0.8;
    beaconMesh.castShadow = true;
    beacon.add(beaconMesh);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.35, 0.48, 32),
      new THREE.MeshBasicMaterial({
        color: victim.rescued ? 0x22c55e : 0xfb7185,
        transparent: true,
        opacity: 0.75,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.025;
    beacon.add(ring);
    beacon.position.set(position.x, 0, position.z);
    beacon.userData.pulsing = true;
    beacon.userData.rescued = Boolean(victim.rescued);
    beacon.name = "victim-beacon";
    this.mapGroup.add(beacon);
  }

  /** Sincroniza el modelo del dron con la posición y batería de DroneAgent. */
  setDrone(droneAgent, options = {}) {
    if (!this.drone) {
      this.drone = new DroneMesh({
        mapSize: this.mapSize,
        cellSize: this.cellSize,
        position: this.dronePositionFromAgent(droneAgent),
        ...options,
      });
      this.scene.add(this.drone.getObject3D());
    }
    this.drone.sync(droneAgent);
  }

  dronePositionFromAgent(droneAgent) {
    return { x: droneAgent?.x ?? droneAgent?.base?.x ?? 0,
      z: droneAgent?.z ?? droneAgent?.base?.z ?? 0 };
  }

  /**
   * Actualiza zonas circulares de clústeres y marcadores de centroides.
   * clusters admite listas de puntos o objetos con centroid/points.
   */
  renderClusters(clusters = [], centroids = []) {
    while (this.clusterGroup.children.length) {
      const child = this.clusterGroup.children[0];
      this.clusterGroup.remove(child);
      this.disposeObjectResources(child);
    }

    clusters.forEach((cluster, index) => {
      const points = Array.isArray(cluster) ? cluster :
        (cluster.points ?? cluster.victims ?? []);
      let centroid = centroids[index] ??
        (Array.isArray(cluster) ? null : cluster.centroid);
      if (!centroid && points.length) {
        const sums = points.reduce((total, point) => ({
          x: total.x + (point.x ?? point[0]),
          z: total.z + (point.z ?? point[1]),
        }), { x: 0, z: 0 });
        centroid = { x: sums.x / points.length, z: sums.z / points.length };
      }
      if (!centroid) return;

      const coordinate = Array.isArray(centroid)
        ? { x: centroid[0], z: centroid[1] }
        : { x: centroid.x, z: centroid.z };
      const position = this.gridToWorld(coordinate.x, coordinate.z);
      const distances = points.map((point) =>
        Math.hypot(
          (point.x ?? point[0]) - coordinate.x,
          (point.z ?? point[1]) - coordinate.z,
        ));
      const radius = Math.max(1.2, ...(distances.length ? distances : [1.2])) + 0.8;
      const color = CLUSTER_COLORS[index % CLUSTER_COLORS.length];

      const zone = new THREE.Mesh(
        new THREE.CircleGeometry(radius, 48),
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.16,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      zone.rotation.x = -Math.PI / 2;
      zone.position.set(position.x, 0.045, position.z);
      zone.name = "cluster-zone";
      this.clusterGroup.add(zone);

      const marker = new THREE.Mesh(
        new THREE.CylinderGeometry(0.16, 0.28, 0.68, 24),
        new THREE.MeshStandardMaterial({
          color,
          emissive: color,
          emissiveIntensity: 1.1,
          roughness: 0.25,
        }),
      );
      marker.position.set(position.x, 0.34, position.z);
      marker.castShadow = true;
      marker.name = "cluster-centroid";
      this.clusterGroup.add(marker);
    });
  }

  /** Selecciona un algoritmo y registra la función que ejecuta un paso. */
  setAlgorithm(name, stepCallback = null) {
    this.selectedAlgorithm = name;
    this.stepCallback = stepCallback;
  }

  startAnimation() {
    this.running = true;
  }

  resumeAnimation() {
    this.running = true;
  }

  pauseAnimation() {
    this.running = false;
  }

  setAnimationSpeed(speed) {
    const numericSpeed = Number(speed);
    if (!Number.isFinite(numericSpeed) || numericSpeed <= 0) {
      throw new RangeError("La velocidad debe ser mayor que cero");
    }
    this.animationSpeed = numericSpeed;
  }

  setSpeed(speed) {
    this.setAnimationSpeed(speed);
  }

  /** Ejecuta exactamente un paso del algoritmo seleccionado. */
  stepAnimation() {
    if (!this.stepCallback) return false;
    const state = this.stepCallback();
    if (state === false) this.pauseAnimation();
    return state !== false;
  }

  step() {
    return this.stepAnimation();
  }

  stopAnimation() {
    this.running = false;
    this.accumulator = 0;
  }

  bindResize() {
    const resize = () => {
      const width = this.container.clientWidth || 800;
      const height = this.container.clientHeight || 600;
      this.camera.aspect = width / height;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(width, height);
    };
    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(resize);
      this.resizeObserver.observe(this.container);
    } else {
      window.addEventListener("resize", resize);
    }
  }

  animate() {
    const animateFrame = () => {
      this.animationFrame = requestAnimationFrame(animateFrame);
      const delta = Math.min(this.clock.getDelta(), 0.05);
      this.controls.update();
      if (this.drone) this.drone.update(delta);
      for (const cloud of this.cloudGroup.children) {
        cloud.position.x += delta * cloud.userData.speed;
        if (cloud.position.x > 24) cloud.position.x = -24;
      }

      for (const beacon of this.mapGroup.children) {
        if (beacon.name === "victim-beacon" && beacon.userData.pulsing) {
          const pulse = 1 + Math.sin(performance.now() * 0.005 +
            beacon.position.x) * 0.12;
          beacon.children[0].scale.set(pulse, pulse, pulse);
          beacon.children[1].material.opacity = 0.55 + pulse * 0.2;
        }
      }

      if (this.running && this.stepCallback) {
        this.accumulator += delta * this.animationSpeed;
        if (this.accumulator >= this.stepInterval) {
          this.accumulator %= this.stepInterval;
          this.stepAnimation();
        }
      }
      this.renderer.render(this.scene, this.camera);
    };
    animateFrame();
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.stopAnimation();
    if (this.animationFrame) cancelAnimationFrame(this.animationFrame);
    if (this.resizeObserver) this.resizeObserver.disconnect();
    this.controls.dispose();
    this.disposeObjectResources(this.scene);
    this.renderer.dispose();
  }
}

export default SceneManager;
