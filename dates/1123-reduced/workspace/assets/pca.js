"use strict";

const payload = JSON.parse(document.querySelector("#pca-data").textContent);
const controls = {
  showClass0: document.querySelector("#show-class-0"),
  showClass1: document.querySelector("#show-class-1"),
  pointSize: document.querySelector("#point-size"),
  class1SizeRatio: document.querySelector("#class-1-size-ratio"),
};
const splitSelect = document.querySelector("#split-select");
const indicatorSelect = document.querySelector("#indicator-select");
const defaultRatios = [1.75, 1, 1.75, 2, 1.75, 1.75, 2, 2, 3, 1.25, 2.25, 1.25, 2.25, 1.25, 1.5, 2.5];
const indicatorRatios = [...defaultRatios];
const plots = [];
const cards = [];
let activeSplit = "iv";

for (const [index, indicator] of payload.indicators.entries()) {
  const option = document.createElement("option");
  option.value = String(index);
  option.textContent = indicator.replace("result_", "");
  indicatorSelect.appendChild(option);
}

function summary(values, labels) {
  const count0 = values.reduce((total, value) => total + Number(value === 0), 0);
  const count1 = values.length - count0;
  return `${labels[0]} ${count0.toLocaleString()} (${(100 * count0 / values.length).toFixed(2)}%) · ` +
    `${labels[1]} ${count1.toLocaleString()} (${(100 * count1 / values.length).toFixed(2)}%)`;
}

function selectedMode() {
  return document.querySelector('input[name="color-by"]:checked').value;
}

function updateMode() {
  const mode = selectedMode();
  const settings = COLOR_MODES[mode];
  const indicator = Number(indicatorSelect.value || 0);
  indicatorSelect.disabled = mode !== "indicator";
  controls.class1SizeRatio.disabled = mode !== "indicator";
  document.querySelector("#class-ratio-control").classList.toggle("is-disabled", mode !== "indicator");
  if (mode === "indicator") controls.class1SizeRatio.value = String(indicatorRatios[indicator]);
  document.querySelector("#class-1-size-ratio-value").textContent =
    `${Number(controls.class1SizeRatio.value).toFixed(2).replace(/\.?0+$/, "")}×`;
  document.querySelector("#class-0-label").textContent = settings.labels[0];
  document.querySelector("#class-1-label").textContent = settings.labels[1];

  for (const [index, plot] of plots.entries()) {
    const card = cards[index];
    for (const label of [0, 1]) {
      card.querySelector(`.legend-label-${label}`).textContent = settings.labels[label];
      const color = settings.colors[label];
      card.querySelector(`.legend-dot-${label}`).style.background =
        `rgba(${color.slice(0, 3).map(value => Math.round(value * 255)).join(",")},${color[3]})`;
    }
    const values = mode === "sex" ? plot.model.sex :
      mode === "indicator" ? plot.model.indicator_labels[indicator] : plot.model.health_labels;
    card.querySelector(".count").textContent =
      (mode === "indicator" ? `${payload.indicators[indicator].replace("result_", "")} · ` : "") +
      summary(values, settings.labels);
    plot.setColorMode(mode, indicator);
  }
}

function replaceData(plot, model) {
  plot.model = model;
  plot.coordinateScale = model.display_scale;
  plot.coordinates = new Float32Array(model.coordinates.flat());
  plot.healthLabels = new Float32Array(model.health_labels);
  plot.sexLabels = new Float32Array(model.sex);
  plot.indicatorLabels = model.indicator_labels.map(values => new Float32Array(values));
  const gl = plot.gl;
  if (gl) {
    gl.bindBuffer(gl.ARRAY_BUFFER, plot.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, plot.coordinates, gl.STATIC_DRAW);
  }
  plot.hideTooltip();
}

function showSplit(alias) {
  activeSplit = alias;
  const split = payload.splits[alias];
  document.querySelector("#description").textContent =
    `${split.title} · ${split.models[0].coordinates.length.toLocaleString()} 名患者 · ` +
    `原始16维平均 logits 的三维 PCA · ResNet50 与 RETFound`;
  for (const [index, model] of split.models.entries()) {
    if (!plots[index]) {
      const card = document.querySelector("#plot-template").content.firstElementChild.cloneNode(true);
      document.querySelector("#plots").appendChild(card);
      cards.push(card);
      plots.push(new Scatter3D(card, model, {
        indicators: payload.indicators, display_scale: model.display_scale,
      }, controls));
    } else {
      replaceData(plots[index], model);
    }
    cards[index].querySelector("h2").textContent = model.display_name;
    const variance = model.explained_variance_ratio;
    cards[index].querySelector(".variance").textContent =
      `PC1–3解释方差 ${(100 * variance.reduce((sum, value) => sum + value, 0)).toFixed(1)}% ` +
      `(${variance.map(value => `${(100 * value).toFixed(1)}%`).join(" / ")})`;
  }
  updateMode();
  document.documentElement.dataset.ready = "true";
  document.documentElement.dataset.split = alias;
}

for (const element of [controls.showClass0, controls.showClass1, controls.pointSize]) {
  element.addEventListener("input", () => plots.forEach(plot => { plot.render(); plot.hideTooltip(); }));
}
controls.class1SizeRatio.addEventListener("input", () => {
  indicatorRatios[Number(indicatorSelect.value)] = Number(controls.class1SizeRatio.value);
  updateMode();
});
indicatorSelect.addEventListener("change", updateMode);
splitSelect.addEventListener("change", () => showSplit(splitSelect.value));
for (const radio of document.querySelectorAll('input[name="color-by"]')) radio.addEventListener("change", updateMode);
document.querySelector("#reset-view").addEventListener("click", () => plots.forEach(plot => plot.resetView()));

try {
  showSplit("iv");
} catch (error) {
  document.querySelector("#description").textContent = `绘制失败：${error.message}`;
  document.documentElement.dataset.error = error.message;
  console.error(error);
}
