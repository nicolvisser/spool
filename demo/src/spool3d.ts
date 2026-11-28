import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

import type { Segment } from "./draw";
import type { SpoolOutput, SpoolWordsOutput } from "./infer";

export type SpoolPhasorData = Pick<SpoolOutput | SpoolWordsOutput, "cosRaw" | "sinRaw" | "peaks">;

export interface Spool3DCallbacks {
  onHover: (segmentIndex: number | null) => void;
  onClick: (segmentIndex: number) => void;
}

const TIME_SCALE = 2.4;
const RADIUS = 1.0;
const TRAIL_SECONDS = 0.45;
const TRAIL_POINTS = 72;

const SPEECH_PALETTE = [
  "#5aa9c4",
  "#e09f5a",
  "#6cc070",
  "#a89be0",
  "#e07b9b",
];
const SIL_COLOR = "#5a6472";

export function segmentColorHex(index: number, isSil: boolean): string {
  if (isSil) return SIL_COLOR;
  return SPEECH_PALETTE[index % SPEECH_PALETTE.length];
}

export class Spool3DView {
  private container: HTMLElement;
  private callbacks: Spool3DCallbacks;

  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private resizeObserver: ResizeObserver;

  private dataGroup = new THREE.Group();
  private segmentMeshes: THREE.Mesh[] = [];
  private hitMeshes: THREE.Mesh[] = [];
  private baseColors: THREE.Color[] = [];
  private isSilFlags: boolean[] = [];

  // Curve data for smooth sampling
  private cosData: Float32Array = new Float32Array();
  private sinData: Float32Array = new Float32Array();
  private segments: Segment[] = [];
  private duration = 0;
  private sampleRate = 16000;
  private hop = 320;

  // Animated playhead head + shiny trail
  private headGroup = new THREE.Group();
  private headLight: THREE.PointLight;
  private trailLine: THREE.Line;
  private trailLineGeom: THREE.BufferGeometry;
  private trailPoints: THREE.Points;
  private trailPointsGeom: THREE.BufferGeometry;
  private glowTexture: THREE.CanvasTexture;

  private hoverIdx: number | null = null;
  private activeIdx: number | null = null;
  private playheadTime: number | null = null;
  private followPlayhead = true;
  private focusTargetX: number | null = null;

  private rafId = 0;
  private pointerDownPos = { x: 0, y: 0 };

  constructor(container: HTMLElement, callbacks: Spool3DCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#090c11");
    this.scene.fog = new THREE.FogExp2("#090c11", 0.028);

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.05, 120);
    this.camera.position.set(0, 2.3, 6.2);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.innerHTML = "";
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 1.4;
    this.controls.maxDistance = 30;
    this.controls.addEventListener("start", () => {
      this.focusTargetX = null;
    });

    // Lighting
    const ambient = new THREE.AmbientLight("#b9c9de", 0.7);
    this.scene.add(ambient);
    const keyLight = new THREE.DirectionalLight("#ffffff", 1.1);
    keyLight.position.set(5, 8, 6);
    this.scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight("#64b5f6", 0.55);
    rimLight.position.set(-6, -4, -6);
    this.scene.add(rimLight);

    this.scene.add(this.dataGroup);

    // Glow sprite texture for shiny bead & trail particles
    this.glowTexture = createGlowTexture();

    // Animated head + point light
    const headMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.072, 20, 20),
      new THREE.MeshBasicMaterial({ color: "#fff8e1" }),
    );
    const headHalo = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: this.glowTexture,
        color: "#ffd06b",
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    headHalo.scale.set(0.62, 0.62, 1);
    this.headLight = new THREE.PointLight("#ffcf6e", 4.0, 3.8, 1.5);
    this.headGroup.add(headMesh, headHalo, this.headLight);
    this.headGroup.visible = false;
    this.scene.add(this.headGroup);

    // Shiny trail (additive glowing line + sparkling particles)
    this.trailLineGeom = new THREE.BufferGeometry();
    this.trailLineGeom.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3),
    );
    this.trailLineGeom.setAttribute(
      "color",
      new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3),
    );
    this.trailLine = new THREE.Line(
      this.trailLineGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.95,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.trailLine.visible = false;
    this.scene.add(this.trailLine);

    this.trailPointsGeom = new THREE.BufferGeometry();
    this.trailPointsGeom.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3),
    );
    this.trailPointsGeom.setAttribute(
      "color",
      new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3),
    );
    this.trailPoints = new THREE.Points(
      this.trailPointsGeom,
      new THREE.PointsMaterial({
        size: 0.22,
        map: this.glowTexture,
        vertexColors: true,
        transparent: true,
        opacity: 0.9,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        sizeAttenuation: true,
      }),
    );
    this.trailPoints.visible = false;
    this.scene.add(this.trailPoints);

    // Pointer interaction
    const dom = this.renderer.domElement;
    dom.addEventListener("pointermove", this.onPointerMove);
    dom.addEventListener("pointerleave", this.onPointerLeave);
    dom.addEventListener("pointerdown", this.onPointerDown);
    dom.addEventListener("pointerup", this.onPointerUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    this.startLoop();
  }

  setFollowPlayhead(enabled: boolean): void {
    this.followPlayhead = enabled;
  }

  resetView(): void {
    this.focusTargetX = null;
    const span = Math.max(4, this.duration * TIME_SCALE);
    const dist = Math.min(18, Math.max(4.8, span * 0.72));
    this.controls.target.set(0, 0, 0);
    this.camera.position.set(-span * 0.16, 2.2, dist);
    this.controls.update();
  }

  focusSegment(index: number): void {
    const seg = this.segments[index];
    if (!seg) return;
    const midTime = (seg.startTime + seg.endTime) * 0.5;
    this.focusTargetX = this.timeToX(midTime);
  }

  setData(
    spool: SpoolPhasorData,
    segments: Segment[],
    silenceId: number | null,
    duration: number,
    sampleRate: number,
    hop: number,
  ): void {
    this.clearSceneData();
    this.cosData = spool.cosRaw;
    this.sinData = spool.sinRaw;
    this.segments = segments;
    this.duration = duration;
    this.sampleRate = sampleRate;
    this.hop = hop;

    const lengthX = Math.max(0.5, duration * TIME_SCALE);
    const xStart = -lengthX / 2;
    const xEnd = lengthX / 2;

    // 1. Subtle cylindrical spool guide (translucent shell + end caps + cos=+1 ridge line)
    const cylGeom = new THREE.CylinderGeometry(RADIUS, RADIUS, lengthX, 36, 1, true);
    cylGeom.rotateZ(Math.PI / 2);
    const cylMat = new THREE.MeshBasicMaterial({
      color: "#223042",
      transparent: true,
      opacity: 0.12,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.dataGroup.add(new THREE.Mesh(cylGeom, cylMat));

    // Faint longitudinal guide lines around the cylinder (0°, 90°, 180°, 270°)
    const angles = [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2];
    for (const a of angles) {
      const y = Math.cos(a) * RADIUS;
      const z = Math.sin(a) * RADIUS;
      const g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(xStart, y, z),
        new THREE.Vector3(xEnd, y, z),
      ]);
      const isPeakAxis = a === 0;
      const m = new THREE.LineBasicMaterial({
        color: isPeakAxis ? "#ff5f56" : "#304056",
        transparent: true,
        opacity: isPeakAxis ? 0.35 : 0.22,
      });
      this.dataGroup.add(new THREE.Line(g, m));
    }

    // Center time axis
    const axisGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(xStart, 0, 0),
      new THREE.Vector3(xEnd, 0, 0),
    ]);
    this.dataGroup.add(
      new THREE.Line(
        axisGeom,
        new THREE.LineBasicMaterial({ color: "#4a5a70", transparent: true, opacity: 0.35 }),
      ),
    );

    // 2. Boundary rings & red peak dots at detected peaks
    const ringGeom = new THREE.TorusGeometry(RADIUS, 0.008, 8, 48);
    ringGeom.rotateY(Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: "#ff5f56",
      transparent: true,
      opacity: 0.28,
    });
    const peakGeom = new THREE.SphereGeometry(0.052, 14, 14);
    const peakMat = new THREE.MeshBasicMaterial({ color: "#ff5f56" });

    for (let f = 0; f < spool.peaks.length; f += 1) {
      if (spool.peaks[f] !== 1) continue;
      const t = ((f + 0.5) * hop) / sampleRate;
      const x = this.timeToX(t);
      const ring = new THREE.Mesh(ringGeom, ringMat);
      ring.position.set(x, 0, 0);
      this.dataGroup.add(ring);

      const p = this.sampleCurveAtTime(t);
      const dot = new THREE.Mesh(peakGeom, peakMat);
      dot.position.copy(p);
      this.dataGroup.add(dot);
    }

    // 3. Per-segment spiral tubes (clickable & hoverable)
    const hitMat = new THREE.MeshBasicMaterial({ visible: false });

    segments.forEach((seg, idx) => {
      const pts: THREE.Vector3[] = [];
      const fStart = Math.max(0, seg.startFrame);
      const fEnd = Math.min(this.cosData.length - 1, seg.endFrame);
      for (let f = fStart; f <= fEnd; f += 1) {
        const t = ((f + 0.5) * hop) / sampleRate;
        pts.push(
          new THREE.Vector3(
            this.timeToX(t),
            this.cosData[f] * RADIUS,
            this.sinData[f] * RADIUS,
          ),
        );
      }
      if (pts.length < 2) {
        const t0 = seg.startTime;
        const t1 = Math.max(t0 + 0.01, seg.endTime);
        pts.push(this.sampleCurveAtTime(t0), this.sampleCurveAtTime(t1));
      }

      const curve = new THREE.CatmullRomCurve3(pts);
      const tubularSegs = Math.max(8, (pts.length - 1) * 4);
      const isSil = silenceId !== null && seg.unit === silenceId;
      const baseColor = new THREE.Color(segmentColorHex(idx, isSil));

      const tubeGeom = new THREE.TubeGeometry(curve, tubularSegs, isSil ? 0.022 : 0.036, 10, false);
      const tubeMat = new THREE.MeshStandardMaterial({
        color: baseColor.clone(),
        emissive: baseColor.clone(),
        emissiveIntensity: isSil ? 0.08 : 0.22,
        roughness: 0.35,
        metalness: 0.2,
      });
      const mesh = new THREE.Mesh(tubeGeom, tubeMat);
      mesh.userData.segmentIndex = idx;
      this.dataGroup.add(mesh);
      this.segmentMeshes.push(mesh);
      this.baseColors.push(baseColor);
      this.isSilFlags.push(isSil);

      // Slightly wider invisible hit-target tube for effortless clicking
      const hitGeom = new THREE.TubeGeometry(curve, Math.max(6, pts.length * 2), 0.11, 6, false);
      const hitMesh = new THREE.Mesh(hitGeom, hitMat);
      hitMesh.userData.segmentIndex = idx;
      this.dataGroup.add(hitMesh);
      this.hitMeshes.push(hitMesh);
    });

    this.resetView();
    this.updateHighlights();
  }

  clear(): void {
    this.clearSceneData();
    this.cosData = new Float32Array();
    this.sinData = new Float32Array();
    this.segments = [];
    this.duration = 0;
    this.playheadTime = null;
    this.headGroup.visible = false;
    this.trailLine.visible = false;
    this.trailPoints.visible = false;
  }

  setHighlight(hoverIdx: number | null, activeIdx: number | null): void {
    if (this.hoverIdx === hoverIdx && this.activeIdx === activeIdx) return;
    this.hoverIdx = hoverIdx;
    this.activeIdx = activeIdx;
    this.updateHighlights();
  }

  setPlayhead(time: number | null, isPlaying: boolean): void {
    this.playheadTime = time;
    if (time === null || this.cosData.length === 0 || this.duration <= 0) {
      this.headGroup.visible = false;
      this.trailLine.visible = false;
      this.trailPoints.visible = false;
      return;
    }

    const headPos = this.sampleCurveAtTime(time);
    this.headGroup.position.copy(headPos);
    this.headGroup.visible = true;

    // Build shiny trail behind current playhead time
    const linePos = this.trailLineGeom.attributes.position as THREE.BufferAttribute;
    const lineCol = this.trailLineGeom.attributes.color as THREE.BufferAttribute;
    const ptPos = this.trailPointsGeom.attributes.position as THREE.BufferAttribute;
    const ptCol = this.trailPointsGeom.attributes.color as THREE.BufferAttribute;

    const headColor = new THREE.Color("#fff8dc");
    const midColor = new THREE.Color("#ffb347");
    const tailColor = new THREE.Color("#4ec5e6");
    const tmp = new THREE.Color();

    for (let i = 0; i < TRAIL_POINTS; i += 1) {
      const frac = i / (TRAIL_POINTS - 1); // 0 = head, 1 = tail
      const sampleT = Math.max(0, time - frac * TRAIL_SECONDS);
      const p = this.sampleCurveAtTime(sampleT);

      linePos.setXYZ(i, p.x, p.y, p.z);
      ptPos.setXYZ(i, p.x, p.y, p.z);

      const intensity = Math.pow(1 - frac, 1.75);
      if (frac < 0.35) {
        tmp.copy(headColor).lerp(midColor, frac / 0.35);
      } else {
        tmp.copy(midColor).lerp(tailColor, (frac - 0.35) / 0.65);
      }
      lineCol.setXYZ(i, tmp.r * intensity, tmp.g * intensity, tmp.b * intensity);
      ptCol.setXYZ(i, tmp.r * intensity, tmp.g * intensity, tmp.b * intensity);
    }

    linePos.needsUpdate = true;
    lineCol.needsUpdate = true;
    ptPos.needsUpdate = true;
    ptCol.needsUpdate = true;

    const hasTrail = time > 0.005;
    this.trailLine.visible = hasTrail;
    this.trailPoints.visible = hasTrail;

    if (isPlaying && this.followPlayhead) {
      this.focusTargetX = headPos.x;
    }
  }

  private updateHighlights(): void {
    for (let i = 0; i < this.segmentMeshes.length; i += 1) {
      const mesh = this.segmentMeshes[i];
      const mat = mesh.material as THREE.MeshStandardMaterial;
      const base = this.baseColors[i];
      const isSil = this.isSilFlags[i];
      const isHover = i === this.hoverIdx;
      const isActive = i === this.activeIdx;

      if (isActive) {
        mat.color.copy(base).lerp(new THREE.Color("#ffffff"), 0.35);
        mat.emissive.copy(base);
        mat.emissiveIntensity = 0.95;
      } else if (isHover) {
        mat.color.copy(base).lerp(new THREE.Color("#ffffff"), 0.2);
        mat.emissive.copy(base);
        mat.emissiveIntensity = 0.62;
      } else {
        mat.color.copy(base);
        mat.emissive.copy(base);
        mat.emissiveIntensity = isSil ? 0.08 : 0.22;
      }
    }
  }

  private timeToX(t: number): number {
    return (t - this.duration * 0.5) * TIME_SCALE;
  }

  private sampleCurveAtTime(t: number): THREE.Vector3 {
    const n = this.cosData.length;
    if (n === 0) return new THREE.Vector3();
    const clampedT = Math.min(Math.max(t, 0), this.duration);
    const fFloat = (clampedT * this.sampleRate) / this.hop - 0.5;
    const f0 = Math.min(n - 1, Math.max(0, Math.floor(fFloat)));
    const f1 = Math.min(n - 1, f0 + 1);
    const alpha = Math.min(1, Math.max(0, fFloat - f0));

    const c = this.cosData[f0] * (1 - alpha) + this.cosData[f1] * alpha;
    const s = this.sinData[f0] * (1 - alpha) + this.sinData[f1] * alpha;
    return new THREE.Vector3(this.timeToX(clampedT), c * RADIUS, s * RADIUS);
  }

  private pickSegment(event: PointerEvent): number | null {
    if (this.hitMeshes.length === 0) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.hitMeshes, false);
    if (hits.length === 0) return null;
    const idx = hits[0].object.userData.segmentIndex;
    return typeof idx === "number" ? idx : null;
  }

  private onPointerMove = (event: PointerEvent): void => {
    const idx = this.pickSegment(event);
    this.renderer.domElement.style.cursor = idx !== null ? "pointer" : "grab";
    if (idx !== this.hoverIdx) {
      this.callbacks.onHover(idx);
    }
  };

  private onPointerLeave = (): void => {
    this.renderer.domElement.style.cursor = "grab";
    if (this.hoverIdx !== null) {
      this.callbacks.onHover(null);
    }
  };

  private onPointerDown = (event: PointerEvent): void => {
    this.pointerDownPos = { x: event.clientX, y: event.clientY };
  };

  private onPointerUp = (event: PointerEvent): void => {
    const dx = event.clientX - this.pointerDownPos.x;
    const dy = event.clientY - this.pointerDownPos.y;
    if (dx * dx + dy * dy > 25) return; // Dragged to orbit, not a click
    const idx = this.pickSegment(event);
    if (idx !== null) {
      this.callbacks.onClick(idx);
    }
  };

  private handleResize(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w <= 0 || h <= 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  private clearSceneData(): void {
    while (this.dataGroup.children.length > 0) {
      const obj = this.dataGroup.children[0];
      this.dataGroup.remove(obj);
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Line) {
        obj.geometry.dispose();
        if (Array.isArray(obj.material)) {
          obj.material.forEach((m) => m.dispose());
        } else {
          obj.material.dispose();
        }
      }
    }
    this.segmentMeshes = [];
    this.hitMeshes = [];
    this.baseColors = [];
    this.isSilFlags = [];
  }

  private startLoop(): void {
    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      if (this.container.clientWidth <= 0 || this.container.clientHeight <= 0) {
        return;
      }
      if (this.focusTargetX !== null) {
        const delta = (this.focusTargetX - this.controls.target.x) * 0.1;
        this.controls.target.x += delta;
        this.camera.position.x += delta;
        if (Math.abs(this.focusTargetX - this.controls.target.x) < 0.01) {
          this.focusTargetX = null;
        }
      }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.clearSceneData();
    this.glowTexture.dispose();
    this.renderer.dispose();
  }
}

function createGlowTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, "rgba(255, 255, 255, 1)");
  grad.addColorStop(0.28, "rgba(255, 232, 165, 0.85)");
  grad.addColorStop(0.65, "rgba(120, 200, 235, 0.25)");
  grad.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(canvas);
}
