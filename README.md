# La Nueva Frontera del Rescate — Simulador Autónomo 3D (Equipo 05)

**Prototipo desplegado:** [https://dronrescate.netlify.app/](https://dronrescate.netlify.app/)

## Problema y quién lo sufre

Tras un sismo de gran magnitud en zonas urbanas densas, los equipos de primera respuesta sufren retrasos críticos en la localización de víctimas debido al colapso de vías de acceso. Los drones de exploración agotan prematuramente sus baterías al navegar con rutas ineficientes frente a escombros e imprevistos del terreno.

## Modo base y técnicas comparadas

- **Modo Base (Reactivo Estocástico):** heurística ciega que avanza hacia la víctima y, al encontrar un obstáculo, elige una celda libre adyacente al azar; puede entrar en bucles y agotar la batería.
- **Técnicas Parte 1 — Búsqueda en Grafos (Bloque 1):** Búsqueda en Anchura (`BFS`) y búsqueda informada `A*` con distancia Manhattan sobre cuadrículas de 20×20, visualizadas en Three.js.
- **Técnicas Parte 2 — Aprendizaje Automático (Bloque 2):**
  - **Aprendizaje supervisado por imitación:** `KNN`, Árbol de Decisión (`CART`) y Perceptrón Multicapa (`MLP` con TensorFlow.js), entrenados con aproximadamente 3,000 muestras de rutas óptimas de A* y división 80% entrenamiento / 20% prueba.
  - **Aprendizaje no supervisado:** `K-Means` agrupa víctimas por ubicación y densidad para priorizar zonas de rescate.

## Tabla de resultados — Benchmark de 30 corridas

| Técnica | Bloque | Validación ML (80/20) | Víctimas Rescatadas | Batería Restante (%) | Nodos/Pasos | Tiempo (ms) | Corridas |
|---|---|---:|---:|---:|---:|---:|---:|
| Modo Base (Reactivo) | Base | — | 1.13 ± 1.28 | 4.1% | 95.93 ± 15.24 | 0.2 | 30 |
| BFS | Bloque 1 | — | 4.00 ± 0.00 | 56.8% | 3224.07 ± 1238.58 | 2.2 | 30 |
| A* | Bloque 1 | — | 4.00 ± 0.00 | 56.8% | 706.23 ± 293.59 | 0.9 | 30 |
| KNN Imitador | Bloque 2 | Accuracy 0.847 / F1 Macro 0.772 | 1.33 ± 1.22 | 3.8% | 96.20 ± 14.41 | 56.4 | 30 |
| Árbol de Decisión (CART) | Bloque 2 | Accuracy 0.422 / F1 Macro 0.162 | 0.03 ± 0.18 | 0.0% | 100.00 ± 0.00 | 0.0 | 30 |
| MLP Red Neuronal | Bloque 2 | Accuracy 0.842 / F1 Macro 0.745 | 1.23 ± 1.15 | 0.0% | 100.00 ± 0.00 | 1279.3 | 30 |
| K-Means + A* Priorizado | Bloque 2 | Silhouette 0.00* | 4.00 ± 0.00 | 56.7% | 713.20 ± 347.07 | 1.0 | 30 |

*Accuracy y F1 Macro corresponden a la evaluación 80/20. La batería y el tiempo se muestran como medias; víctimas y nodos/pasos como media ± desviación estándar. El Silhouette `0.00*` es el valor centinela de la implementación: en esa corrida se usó K=4 para 4 víctimas, por lo que el coeficiente no queda definido.*

## Cómo ejecutarlo — Despliegue y local

**Web:** https://ai-2026-2-equipo05-dron-rescate.netlify.app/
```text
js/core/     Mapa, navegación y agente
js/ml/       Dataset, clasificadores, métricas y benchmark
js/scene/    Escena Three.js y modelo del dron
js/ui/       Dashboard y tabla de resultados
css/         Estilos y animaciones
```

Para ejecutarlo localmente, desde la raíz del proyecto inicia un servidor estático:

```bash
npx serve .
```

Abre la URL que indique el servidor (normalmente `http://localhost:3000`). También puedes usar la extensión Live Server de VS Code. Se requiere servir la página por HTTP debido al uso de ES Modules; TensorFlow.js, Three.js y las fuentes externas requieren conexión a Internet.

## Declaración de uso de IA Generativa y Matriz de Roles

**Uso de IA:** Se utilizó IA generativa como asistencia para el modelo y la escena 3D en Three.js, los estilos Glassmorphism, los algoritmos base de aprendizaje automático y la tabla comparativa. El equipo revisó e integró el motor de interpolación `lerp`, los controles de hiperparámetros en vivo y la validación estadística del benchmark de 30 corridas. **Aislamiento de Raycaster:** confirmar antes de atribuirlo; no se encontró una implementación de `Raycaster` en la estructura revisada.

**Matriz de contribución por integrante**

| Integrante | Rol y módulos desarrollados |
|---|---|---|
| Ronald Borda| Motor de simulación y navegación, Dataset, clasificadores y benchmark (`js/core/`) |
