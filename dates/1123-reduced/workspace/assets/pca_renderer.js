"use strict";

const COLOR_MODES = {
  health: {
    labels: ["健康", "异常"],
    colors: [
      [76 / 255, 120 / 255, 168 / 255, 0.72],
      [228 / 255, 87 / 255, 86 / 255, 0.42],
    ],
  },
  sex: {
    labels: ["性别 0", "性别 1"],
    colors: [
      [24 / 255, 160 / 255, 138 / 255, 0.68],
      [142 / 255, 68 / 255, 173 / 255, 0.56],
    ],
  },
  indicator: {
    labels: ["0 正常", "1 异常"],
    colors: [
      [36 / 255, 83 / 255, 125 / 255, 0.72],
      [238 / 255, 91 / 255, 74 / 255, 0.92],
    ],
  },
};

const vertexSource = `
attribute vec3 aPosition;
attribute float aLabel;
uniform mat3 uRotation;
uniform float uCoordinateScale;
uniform float uZoom;
uniform float uAspect;
uniform float uPointSize;
uniform float uClass1SizeRatio;
uniform float uShowHealthy;
uniform float uShowAbnormal;
varying float vLabel;
varying float vVisible;
varying float vDepth;

void main() {
  vec3 position = uRotation * (aPosition / uCoordinateScale);
  float visible = mix(uShowHealthy, uShowAbnormal, aLabel);
  gl_Position = vec4(position.x * uZoom * uAspect, position.y * uZoom, -position.z * 0.08, 1.0);
  float classSize = mix(1.0, uClass1SizeRatio, aLabel);
  gl_PointSize = visible * uPointSize * classSize * (1.05 + 0.25 * position.z);
  vLabel = aLabel;
  vVisible = visible;
  vDepth = position.z;
}`;

const fragmentSource = `
precision mediump float;
uniform vec4 uHealthyColor;
uniform vec4 uAbnormalColor;
varying float vLabel;
varying float vVisible;
varying float vDepth;

void main() {
  if (vVisible < 0.5) discard;
  vec2 centered = gl_PointCoord - vec2(0.5);
  if (dot(centered, centered) > 0.25) discard;
  vec4 color = mix(uHealthyColor, uAbnormalColor, vLabel);
  float shade = clamp(0.88 + vDepth * 0.10, 0.70, 1.08);
  gl_FragColor = vec4(color.rgb * shade, color.a);
}`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader));
  }
  return shader;
}

function createProgram(gl) {
  const program = gl.createProgram();
  gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  return program;
}

function rotationMatrix(yaw, pitch) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cx = Math.cos(pitch), sx = Math.sin(pitch);
  // Column-major Ry(yaw) * Rx(pitch), matching WebGL mat3 layout.
  return new Float32Array([
    cy, sx * sy, -cx * sy,
    0, cx, sx,
    sy, -sx * cy, cx * cy,
  ]);
}

function rotatePoint(x, y, z, matrix) {
  return [
    matrix[0] * x + matrix[3] * y + matrix[6] * z,
    matrix[1] * x + matrix[4] * y + matrix[7] * z,
    matrix[2] * x + matrix[5] * y + matrix[8] * z,
  ];
}

class Scatter3D {
  constructor(card, model, metadata, controls) {
    this.card = card;
    this.viewport = card.querySelector(".viewport");
    this.canvas = card.querySelector(".webgl-canvas");
    this.overlay = card.querySelector(".overlay-canvas");
    this.tooltip = card.querySelector(".tooltip");
    this.gl = this.canvas.getContext("webgl", { alpha: true, antialias: true });
    this.pointContext = this.gl ? null : this.canvas.getContext("2d");
    if (!this.gl && !this.pointContext) throw new Error("当前浏览器不支持 Canvas 绘图");
    this.canvas.dataset.renderer = this.gl ? "webgl" : "canvas2d";
    this.ctx = this.overlay.getContext("2d");
    this.model = model;
    this.metadata = metadata;
    this.coordinateScale = metadata.display_scale;
    this.controls = controls;
    this.yaw = -0.60;
    this.pitch = 0.42;
    this.zoom = 0.78;
    this.dragging = false;
    this.lastPointer = null;
    this.hoverFrame = null;

    this.coordinates = new Float32Array(model.coordinates.length * 3);
    for (let index = 0; index < model.coordinates.length; index += 1) {
      this.coordinates.set(model.coordinates[index], index * 3);
    }
    this.healthLabels = new Float32Array(model.health_labels);
    this.sexLabels = new Float32Array(model.sex);
    this.indicatorLabels = model.indicator_labels.map(
      (values) => new Float32Array(values),
    );
    this.labels = this.healthLabels;
    this.colorMode = "health";
    this.indicatorIndex = 0;

    this.setupProgram();
    this.bindEvents();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.viewport);
    this.resize();
    card.querySelector(".loading").remove();
  }

  setupProgram() {
    const gl = this.gl;
    if (!gl) return;
    this.program = createProgram(gl);
    gl.useProgram(this.program);

    const positionBuffer = gl.createBuffer();
    this.positionBuffer = positionBuffer;
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.coordinates, gl.STATIC_DRAW);
    const positionLocation = gl.getAttribLocation(this.program, "aPosition");
    gl.enableVertexAttribArray(positionLocation);
    gl.vertexAttribPointer(positionLocation, 3, gl.FLOAT, false, 0, 0);

    this.labelBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.labelBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.labels, gl.DYNAMIC_DRAW);
    const labelLocation = gl.getAttribLocation(this.program, "aLabel");
    gl.enableVertexAttribArray(labelLocation);
    gl.vertexAttribPointer(labelLocation, 1, gl.FLOAT, false, 0, 0);

    this.uniforms = {};
    for (const name of [
      "uRotation", "uCoordinateScale", "uZoom", "uAspect", "uPointSize",
      "uClass1SizeRatio",
      "uShowHealthy", "uShowAbnormal", "uHealthyColor", "uAbnormalColor",
    ]) {
      this.uniforms[name] = gl.getUniformLocation(this.program, name);
    }
    gl.uniform4fv(this.uniforms.uHealthyColor, COLOR_MODES.health.colors[0]);
    gl.uniform4fv(this.uniforms.uAbnormalColor, COLOR_MODES.health.colors[1]);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.DEPTH_TEST);
  }

  setColorMode(mode, indicatorIndex = 0) {
    const settings = COLOR_MODES[mode];
    this.colorMode = mode;
    this.indicatorIndex = indicatorIndex;
    if (mode === "sex") {
      this.labels = this.sexLabels;
    } else if (mode === "indicator") {
      this.labels = this.indicatorLabels[indicatorIndex];
    } else {
      this.labels = this.healthLabels;
    }
    const gl = this.gl;
    if (gl) {
      gl.useProgram(this.program);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.labelBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, this.labels, gl.DYNAMIC_DRAW);
      gl.uniform4fv(this.uniforms.uHealthyColor, settings.colors[0]);
      gl.uniform4fv(this.uniforms.uAbnormalColor, settings.colors[1]);
    }
    this.render();
    this.hideTooltip();
  }

  bindEvents() {
    this.viewport.addEventListener("pointerdown", (event) => {
      this.dragging = true;
      this.lastPointer = [event.clientX, event.clientY];
      this.viewport.classList.add("dragging");
      this.viewport.setPointerCapture(event.pointerId);
      this.hideTooltip();
    });
    this.viewport.addEventListener("pointermove", (event) => {
      if (this.dragging) {
        const dx = event.clientX - this.lastPointer[0];
        const dy = event.clientY - this.lastPointer[1];
        this.yaw += dx * 0.009;
        this.pitch += dy * 0.009;
        this.lastPointer = [event.clientX, event.clientY];
        this.render();
      } else {
        if (this.hoverFrame !== null) cancelAnimationFrame(this.hoverFrame);
        this.hoverFrame = requestAnimationFrame(() => this.findHover(event));
      }
    });
    const endDrag = () => {
      this.dragging = false;
      this.viewport.classList.remove("dragging");
    };
    this.viewport.addEventListener("pointerup", endDrag);
    this.viewport.addEventListener("pointercancel", endDrag);
    this.viewport.addEventListener("pointerleave", () => {
      endDrag();
      this.hideTooltip();
    });
    this.viewport.addEventListener("wheel", (event) => {
      event.preventDefault();
      this.zoom = Math.min(2.4, Math.max(0.35, this.zoom * Math.exp(-event.deltaY * 0.001)));
      this.render();
      this.hideTooltip();
    }, { passive: false });
    this.viewport.addEventListener("dblclick", () => this.resetView());
  }

  resetView() {
    this.yaw = -0.60;
    this.pitch = 0.42;
    this.zoom = 0.78;
    this.render();
    this.hideTooltip();
  }

  resize() {
    const rect = this.viewport.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(rect.width * ratio));
    const height = Math.max(1, Math.round(rect.height * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.overlay.width = width;
      this.overlay.height = height;
      this.overlay.style.width = `${rect.width}px`;
      this.overlay.style.height = `${rect.height}px`;
    }
    this.render();
  }

  render() {
    const gl = this.gl;
    if (!gl) {
      this.renderCanvas();
      return;
    }
    const width = gl.canvas.width;
    const height = gl.canvas.height;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const rotation = rotationMatrix(this.yaw, this.pitch);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.985, 0.989, 0.997, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.program);
    gl.uniformMatrix3fv(this.uniforms.uRotation, false, rotation);
    gl.uniform1f(this.uniforms.uCoordinateScale, this.coordinateScale);
    gl.uniform1f(this.uniforms.uZoom, this.zoom);
    gl.uniform1f(this.uniforms.uAspect, height / width);
    gl.uniform1f(this.uniforms.uPointSize, Number(this.controls.pointSize.value) * ratio);
    const class1SizeRatio = this.colorMode === "indicator"
      ? Number(this.controls.class1SizeRatio.value)
      : 1;
    const showClass0 = this.controls.showClass0.checked ? 1 : 0;
    const showClass1 = this.controls.showClass1.checked ? 1 : 0;
    gl.uniform1f(this.uniforms.uClass1SizeRatio, class1SizeRatio);
    gl.uniform1f(this.uniforms.uShowHealthy, showClass0);
    gl.uniform1f(this.uniforms.uShowAbnormal, showClass1);
    gl.drawArrays(gl.POINTS, 0, this.labels.length);
    // In indicator mode, redraw the rare abnormal class last so it is not hidden
    // by the much more numerous normal points.
    if (this.colorMode === "indicator" && showClass1) {
      gl.uniform1f(this.uniforms.uShowHealthy, 0);
      gl.drawArrays(gl.POINTS, 0, this.labels.length);
      gl.uniform1f(this.uniforms.uShowHealthy, showClass0);
    }
    this.drawAxes(rotation, ratio);
  }

  renderCanvas() {
    const ctx = this.pointContext;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = this.canvas.width / ratio;
    const height = this.canvas.height / ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = "#fbfcfe";
    ctx.fillRect(0, 0, width, height);
    const rotation = rotationMatrix(this.yaw, this.pitch);
    const settings = COLOR_MODES[this.colorMode];
    for (const label of [0, 1]) {
      if (!(label === 0 ? this.controls.showClass0.checked : this.controls.showClass1.checked)) continue;
      const color = settings.colors[label];
      ctx.fillStyle = `rgba(${color.slice(0, 3).map(value => Math.round(value * 255)).join(",")},${color[3]})`;
      const sizeMultiplier = this.colorMode === "indicator" && label === 1
        ? Number(this.controls.class1SizeRatio.value) : 1;
      for (let index = 0; index < this.labels.length; index += 1) {
        if (this.labels[index] !== label) continue;
        const offset = index * 3;
        const point = this.project([
          this.coordinates[offset], this.coordinates[offset + 1], this.coordinates[offset + 2],
        ], rotation, width, height);
        const radius = Math.max(0.25, Number(this.controls.pointSize.value) * sizeMultiplier * (1.05 + 0.25 * point[2]) / 2);
        ctx.beginPath();
        ctx.arc(point[0], point[1], radius, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
    this.drawAxes(rotation, ratio);
  }

  project(point, rotation, cssWidth, cssHeight) {
    const normalized = point.map((value) => value / this.coordinateScale);
    const rotated = rotatePoint(normalized[0], normalized[1], normalized[2], rotation);
    return [
      cssWidth * 0.5 * (1 + rotated[0] * this.zoom * cssHeight / cssWidth),
      cssHeight * 0.5 * (1 - rotated[1] * this.zoom),
      rotated[2],
    ];
  }

  drawAxes(rotation, ratio) {
    const ctx = this.ctx;
    const width = this.overlay.width / ratio;
    const height = this.overlay.height / ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const origin = this.project([0, 0, 0], rotation, width, height);
    const length = this.coordinateScale * 0.64;
    const axes = [
      [[length, 0, 0], "PC1", "#bd4b4a"],
      [[0, length, 0], "PC2", "#3a8256"],
      [[0, 0, length], "PC3", "#416fa1"],
    ];
    ctx.lineWidth = 1.5;
    ctx.font = "600 11px system-ui";
    for (const [point, label, color] of axes) {
      const end = this.project(point, rotation, width, height);
      const angle = Math.atan2(end[1] - origin[1], end[0] - origin[0]);
      const arrowLength = 9;
      const arrowHalfWidth = 4.5;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(origin[0], origin[1]);
      ctx.lineTo(end[0], end[1]);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(end[0], end[1]);
      ctx.lineTo(
        end[0] - arrowLength * Math.cos(angle) + arrowHalfWidth * Math.sin(angle),
        end[1] - arrowLength * Math.sin(angle) - arrowHalfWidth * Math.cos(angle),
      );
      ctx.lineTo(
        end[0] - arrowLength * Math.cos(angle) - arrowHalfWidth * Math.sin(angle),
        end[1] - arrowLength * Math.sin(angle) + arrowHalfWidth * Math.cos(angle),
      );
      ctx.closePath();
      ctx.fill();
      ctx.fillText(
        label,
        end[0] + 8 * Math.cos(angle) - 5 * Math.sin(angle),
        end[1] + 8 * Math.sin(angle) + 5 * Math.cos(angle),
      );
    }
  }

  findHover(event) {
    const rect = this.viewport.getBoundingClientRect();
    const mouseX = event.clientX - rect.left;
    const mouseY = event.clientY - rect.top;
    const rotation = rotationMatrix(this.yaw, this.pitch);
    let bestIndex = -1;
    let bestDistance = 64;
    let bestDepth = -Infinity;
    for (let index = 0; index < this.labels.length; index += 1) {
      const label = this.labels[index];
      if ((label === 0 && !this.controls.showClass0.checked) ||
          (label === 1 && !this.controls.showClass1.checked)) continue;
      const offset = index * 3;
      const screen = this.project(
        [this.coordinates[offset], this.coordinates[offset + 1], this.coordinates[offset + 2]],
        rotation,
        rect.width,
        rect.height,
      );
      const distance = (screen[0] - mouseX) ** 2 + (screen[1] - mouseY) ** 2;
      if (distance < bestDistance || (distance === bestDistance && screen[2] > bestDepth)) {
        bestDistance = distance;
        bestDepth = screen[2];
        bestIndex = index;
      }
    }
    if (bestIndex < 0) {
      this.hideTooltip();
      return;
    }
    const offset = bestIndex * 3;
    const healthText = this.model.health_labels[bestIndex] === 0 ? "健康" : "异常";
    const sexText = `性别 ${this.model.sex[bestIndex]}`;
    const selectedIndicator = this.metadata.indicators[this.indicatorIndex];
    const indicatorValue = this.model.indicator_labels[this.indicatorIndex][bestIndex];
    const indicatorText = this.colorMode === "indicator"
      ? `${selectedIndicator}: ${indicatorValue}（${indicatorValue === 0 ? "正常" : "异常"}）<br>`
      : "";
    this.tooltip.innerHTML =
      `<strong>${healthText} · ${sexText}</strong><br>` +
      `年龄: ${this.model.age[bestIndex]}<br>` +
      indicatorText +
      `source_row: ${this.model.source_rows[bestIndex]}<br>` +
      `PC1: ${this.coordinates[offset].toFixed(3)}<br>` +
      `PC2: ${this.coordinates[offset + 1].toFixed(3)}<br>` +
      `PC3: ${this.coordinates[offset + 2].toFixed(3)}`;
    this.tooltip.hidden = false;
    const left = Math.min(rect.width - 220, Math.max(8, mouseX + 13));
    const top = Math.min(rect.height - 120, Math.max(8, mouseY + 13));
    this.tooltip.style.left = `${left}px`;
    this.tooltip.style.top = `${top}px`;
  }

  hideTooltip() { this.tooltip.hidden = true; }
}

