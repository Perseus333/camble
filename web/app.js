/* UI for the neural calculator: runs engine.js and draws the network.
 *
 * The diagram shows every neuron in the model. Hidden layers are drawn as
 * colour intensity only; the input and output neurons print their actual
 * values, as requested. Weights are drawn as lines whose thickness (and
 * opacity) scale with |w|, so the big connections visibly dominate.
 */

/* Classic script (not a module): browsers treat every file:// URL as its own
 * origin and refuse to load module scripts from disk, which broke the page when
 * index.html was opened directly. Everything is therefore attached to globals
 * by engine.js and weights.js, which load first. */
"use strict";

(function () {

const { calculate, verdictFor, formatG, InputError } = window.CalculatorEngine;
const weights = window.CALCULATOR_WEIGHTS;





const SVG_NS = "http://www.w3.org/2000/svg";

/* Neuron labels, matching the 10-wide input layout produced by encode(). */
const INPUT_LABELS = [
  ["A sign", "+1 positive / 0 negative"],
  ["A is zero", "always 0 outside the rejected zero cases"],
  ["A log10", "log10 of the first operand's magnitude (standardized)"],
  ["op +", "one-hot operator"],
  ["op -", "one-hot operator"],
  ["op *", "one-hot operator"],
  ["op /", "one-hot operator"],
  ["B sign", "+1 positive / 0 negative"],
  ["B is zero", "always 0 outside the rejected zero cases"],
  ["B log10", "log10 of the second operand's magnitude (standardized)"],
];

const OUTPUT_LABELS = [
  ["result sign", "rounded to 0/1 to pick the sign"],
  ["result is zero", "rounded to 0/1; the model never predicts zero here"],
  ["result log10", "un-standardized log10 of the predicted magnitude"],
];

const EXAMPLES = ["5 * 78", "3 + 4", "0.1 + 0.2", "1 / 7", "1e3 / 4.2", "1234 * 5678"];

const state = { weights: null, last: null };

/* ------------------------------------------------------------------ utils */

function el(tag, attrs = {}, parent = null) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

function svgEl(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

/** Short display for a number: keeps small and large values readable. */
function fmt(value) {
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs >= 1e5 || abs < 1e-3) return value.toExponential(3);
  return value.toFixed(4);
}

function fmtWeight(value) {
  const abs = Math.abs(value);
  if (abs !== 0 && (abs >= 1e3 || abs < 1e-3)) return value.toExponential(2);
  return value.toFixed(3);
}

/* -------------------------------------------------------------- tooltip */

const tooltip = document.getElementById("tooltip");

function showTooltip(html, event) {
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  moveTooltip(event);
}

function moveTooltip(event) {
  const pad = 14;
  const rect = tooltip.getBoundingClientRect();
  let x = event.clientX + pad;
  let y = event.clientY + pad;
  if (x + rect.width > window.innerWidth - 8) x = event.clientX - rect.width - pad;
  if (y + rect.height > window.innerHeight - 8) y = event.clientY - rect.height - pad;
  tooltip.style.left = `${Math.max(8, x)}px`;
  tooltip.style.top = `${Math.max(8, y)}px`;
}

function hideTooltip() {
  tooltip.hidden = true;
}

/* --------------------------------------------------------------- readouts */

function renderReadouts(result) {
  const inputList = document.getElementById("input-readout");
  const outputList = document.getElementById("output-readout");
  inputList.innerHTML = "";
  outputList.innerHTML = "";

  const inputs = result ? result.standardizedInput : null;
  INPUT_LABELS.forEach(([name, description], index) => {
    const item = el("li", {}, inputList);
    el("span", { class: "chip-name" }, item).textContent = name;
    const valueEl = el("span", { class: "chip-value" }, item);
    if (inputs) {
      const value = inputs[index];
      valueEl.textContent = fmt(value);
      if (value > 0.5) item.classList.add("up");
      else if (value < -0.5) item.classList.add("down");
      item.addEventListener("mouseenter", (event) =>
        showTooltip(
          `<span class="tip-title">${name}</span>${description}<br>` +
            `value <span class="tip-val">${value.toPrecision(6)}</span><br>` +
            `<span class="tip-val">raw neuron ${index} of 10</span>`,
          event
        )
      );
      item.addEventListener("mousemove", moveTooltip);
      item.addEventListener("mouseleave", hideTooltip);
    } else {
      valueEl.textContent = "\u2014";
      item.classList.add("dim");
    }
  });

  OUTPUT_LABELS.forEach(([name, description], index) => {
    const item = el("li", {}, outputList);
    el("span", { class: "chip-name" }, item).textContent = name;
    const valueEl = el("span", { class: "chip-value" }, item);
    if (result) {
      const value = result.rawOutput[index];
      valueEl.textContent = fmt(value);
      if (value > 0.5) item.classList.add("up");
      else if (value < -0.5) item.classList.add("down");
      const rounded = index < 2 ? `rounded \u2192 ${Math.round(value) === 1 ? 1 : 0}` : "";
      item.addEventListener("mouseenter", (event) =>
        showTooltip(
          `<span class="tip-title">${name}</span>${description}<br>` +
            `value <span class="tip-val">${value.toPrecision(6)}</span>` +
            (rounded ? `<br><span class="tip-val">${rounded}</span>` : ""),
          event
        )
      );
      item.addEventListener("mousemove", moveTooltip);
      item.addEventListener("mouseleave", hideTooltip);
    } else {
      valueEl.textContent = "\u2014";
      item.classList.add("dim");
    }
  });
}

/* --------------------------------------------------------------- diagram */

/* Geometry. The model has 10 inputs, three 64-wide hidden layers and 3 outputs.
 *
 * The viewBox aspect ratio is matched to the container so the diagram fills the
 * space it is given instead of being letterboxed into a short wide strip. A
 * taller box lets the 64 neurons in each hidden layer spread out, which is what
 * makes the weight structure legible rather than muddy.
 */
const GEO = {
  // Reference size; height is recomputed from the container's aspect ratio.
  width: 860,
  height: 900,
  minHeight: 600,
  maxHeight: 1800,
  padLeft: 74,
  padRight: 96,
  padTop: 44,   // leaves room for the layer headings above the first neuron
  padBottom: 30,
  maxNodeR: 5.5,
  minNodeR: 2.2,
  maxStroke: 3.4,
  minStroke: 0.25,
};

/** Recompute the viewBox height so it matches the container's shape. */
function fitGeometry(containerWidth, containerHeight) {
  const ratio = containerHeight / Math.max(1, containerWidth);
  GEO.height = Math.round(
    Math.max(GEO.minHeight, Math.min(GEO.maxHeight, GEO.width * ratio))
  );
}

/** Layer sizes taken from the loaded model: [10, 64, 64, 64, 3]. */
function layerSizes(weights) {
  const sizes = [weights.input_size, ...weights.hidden_layers, weights.output_size];
  return sizes;
}

function layerX(index, count, geo) {
  if (index === 0) return geo.padLeft;
  if (index === count - 1) return geo.width - geo.padRight;
  const span = geo.width - geo.padRight - geo.padLeft;
  return geo.padLeft + (span * index) / (count - 1);
}

/** Vertical positions for a column of n neurons. */
function neuronYs(n, geo) {
  const usable = geo.height - geo.padTop - geo.padBottom;
  if (n === 1) return [geo.padTop + usable / 2];
  // Hidden layers are crowded, so inset them a little to leave room for labels.
  return Array.from({ length: n }, (_, i) => geo.padTop + (usable * i) / (n - 1));
}

/** Radius scaling: a few strong weights would dominate a linear map, so use sqrt. */
function scaleWeights(weights) {
  const flat = [];
  for (const [name, matrix] of Object.entries(weights.state_dict)) {
    if (!name.endsWith(".weight")) continue;
    for (const row of matrix) for (const value of row) flat.push(Math.abs(value));
  }
  flat.sort((a, b) => a - b);
  const max = flat.length ? flat[flat.length - 1] : 1;
  const p50 = flat.length ? flat[Math.floor(0.5 * flat.length)] : 0;
  const p99 = flat.length ? flat[Math.floor(0.99 * flat.length)] : 1;
  return { max, p50, p99, n: flat.length };
}

function normalise(value, max) {
  if (max <= 0) return 0;
  return Math.sqrt(Math.min(1, Math.abs(value) / max));
}

function buildDiagram(weights) {
  const svg = document.getElementById("net");
  svg.innerHTML = "";

  // Match the viewBox shape to the space actually available, so the diagram
  // fills its container rather than sitting in a wide letterboxed strip.
  const wrap = svg.parentElement;
  if (wrap && wrap.clientWidth > 0 && wrap.clientHeight > 0) {
    fitGeometry(wrap.clientWidth, wrap.clientHeight);
  }
  svg.setAttribute("viewBox", `0 0 ${GEO.width} ${GEO.height}`);

  const sizes = layerSizes(weights);
  const stats = scaleWeights(weights);
  const nLayers = sizes.length;

  // Layer headings.
  const headings = ["input", ...weights.hidden_layers.map((_, i) => `hidden ${i + 1}`), "output"];
  const xs = sizes.map((_, i) => layerX(i, nLayers, GEO));
  headings.forEach((label, index) => {
    const text = svgEl("text", { x: xs[index], y: 16, class: "layer-label" }, svg);
    text.textContent =
      index === 0 || index === nLayers - 1 ? label : `${label} (${sizes[index]})`;
  });

  const ys = sizes.map((n) => neuronYs(n, GEO));

  // Live activation per neuron (hidden layers use this for colour only).
  const activations = state.last ? state.last.activations : null;

  // --- weights first, so neurons draw on top ---
  const weightGroup = svgEl("g", { class: "weights" }, svg);
  for (let layer = 0; layer < nLayers - 1; layer++) {
    const matrix = weights.state_dict[`network.${layer * 2}.weight`];
    // matrix[outIndex][inIndex] in torch.nn.Linear.
    const fromYs = ys[layer];
    const toYs = ys[layer + 1];
    for (let outIndex = 0; outIndex < matrix.length; outIndex++) {
      const row = matrix[outIndex];
      for (let inIndex = 0; inIndex < row.length; inIndex++) {
        const value = row[inIndex];
        const strength = normalise(value, stats.max);
        // Thinner connections add haze rather than information, so drop the
        // weakest ones. Measured on this checkpoint, 0.20 keeps roughly a third
        // of the deeper layers' weights (enough to read the structure) while
        // removing the long tail that turned the diagram to mud. Higher values
        // look sparse: 0.28 would drop ~90% of the two middle layers.
        const hide = layer > 0 && strength < 0.20;
        if (hide) continue;
        weightGroup.appendChild(
          svgEl("line", {
            x1: xs[layer], y1: fromYs[inIndex],
            x2: xs[layer + 1], y2: toYs[outIndex],
            stroke: value >= 0 ? "var(--pos)" : "var(--neg)",
            "stroke-width": (GEO.minStroke + strength * (GEO.maxStroke - GEO.minStroke)).toFixed(2),
            "stroke-opacity": (0.05 + 0.55 * strength).toFixed(3),
            "stroke-linecap": "round",
          })
        );
      }
    }
  }

  // --- neurons ---
  const nodeGroup = svgEl("g", { class: "nodes" }, svg);
  sizes.forEach((count, layer) => {
    const isHidden = layer > 0 && layer < nLayers - 1;
    // Size neurons from the vertical gap between them, so a taller diagram
    // yields visibly larger, less crowded nodes.
    const spacing = count > 1
      ? (GEO.height - GEO.padTop - GEO.padBottom) / (count - 1)
      : GEO.height;
    const radius = Math.max(
      GEO.minNodeR,
      Math.min(GEO.maxNodeR, spacing * 0.36)
    );
    for (let index = 0; index < count; index++) {
      let fill = "var(--panel-2)";
      let stroke = "var(--line)";
      let opacity = 1;

      if (activations && activations[layer]) {
        const value = activations[layer][index];
        if (isHidden) {
          // Colour intensity only: no number is shown for hidden neurons.
          const strength = Math.min(1, Math.abs(value) / 4);
          fill = value >= 0 ? "var(--pos)" : "var(--neg)";
          opacity = 0.15 + 0.85 * strength;
          stroke = "none";
        } else {
          fill = value >= 0 ? "var(--pos)" : "var(--neg)";
          stroke = "var(--text)";
        }
      }

      const node = svgEl("g", { class: "node" }, nodeGroup);
      svgEl("circle", {
        cx: xs[layer], cy: ys[layer][index], r: radius,
        fill, stroke, "stroke-width": 0.7, opacity,
      }, node);

      // Input and output neurons are labelled; hidden ones are not.
      if (!isHidden) {
        const isInput = layer === 0;
        const label = isInput
          ? shortInputLabel(index)
          : ["sign", "is zero", "log10"][index];
        const text = svgEl("text", {
          x: isInput ? xs[layer] - radius - 5 : xs[layer] + radius + 5,
          y: ys[layer][index] + 3,
          "text-anchor": isInput ? "end" : "start",
          class: "layer-label",
          "font-size": "8.5px",
        }, node);
        text.textContent = label;

        if (activations && activations[layer]) {
          const shown = layer === 0 ? activations[0][index] : state.last.rawOutput[index];
          const valueText = svgEl("text", {
            x: isInput ? xs[layer] - radius - 5 : xs[layer] + radius + 5,
            y: ys[layer][index] + 12,
            "text-anchor": isInput ? "end" : "start",
            class: "layer-label",
            "font-size": "7.5px",
            opacity: 0.85,
          }, node);
          valueText.textContent = fmt(shown);
        }
      }

      attachNodeTooltip(node, { layer, index, isHidden, weights, activations });
    }
  });

  return { sizes, stats };
}

function shortInputLabel(index) {
  return ["A sign", "A zero", "A log10", "op +", "op -", "op *", "op /",
          "B sign", "B zero", "B log10"][index];
}

function attachNodeTooltip(node, { layer, index, weights, activations }) {
  const lastLayer = weights.hidden_layers.length + 1;
  node.addEventListener("mouseenter", (event) => {
    let title;
    let body;
    if (layer === 0) {
      [title, body] = INPUT_LABELS[index];
    } else if (layer === lastLayer) {
      [title, body] = OUTPUT_LABELS[index];
    } else {
      title = `hidden ${layer}, neuron ${index}`;
      body = "hidden activations are shown by colour only, not by value";
    }

    let lines = `<span class="tip-title">${title}</span>${body}`;
    if (activations) {
      const value = activations[layer]?.[index];
      if (value !== undefined) {
        lines += `<br>activation <span class="tip-val">${value.toPrecision(5)}</span>`;
      }
    }
    showTooltip(lines, event);
  });
  node.addEventListener("mousemove", moveTooltip);
  node.addEventListener("mouseleave", hideTooltip);
}

/* --------------------------------------------------------- run + render */

function setMessage(text, isError) {
  const box = document.getElementById("message");
  if (!text) {
    box.hidden = true;
    box.textContent = "";
    return;
  }
  box.hidden = false;
  box.textContent = text;
  box.classList.toggle("error", Boolean(isError));
}

function renderResult(result) {
  const box = document.getElementById("result");
  document.getElementById("out-predicted").textContent = result.predicted.toPrecision(10);
  document.getElementById("out-exact").textContent = result.trueValue.toPrecision(10);
  document.getElementById("out-error").textContent =
    `${(result.relError * 100).toFixed(4)}%`;

  const verdict = verdictFor(result.relError);
  const verdictEl = document.getElementById("out-verdict");
  verdictEl.textContent = verdict.label;
  verdictEl.className = `verdict ${verdict.kind}`;

  document.getElementById("out-timing").textContent =
    `forward pass ${(result.elapsedMs * 1000).toFixed(1)} \u00b5s in JavaScript`;

  box.hidden = false;
}

function run(text) {
  if (!state.weights) return;
  try {
    const result = calculate(text, state.weights);
    state.last = result;
    setMessage("");
    renderResult(result);
    renderReadouts(result);
    buildDiagram(state.weights);
  } catch (error) {
    if (error instanceof InputError) {
      setMessage(`rejected: ${error.message}`, true);
    } else {
      setMessage(`unexpected error: ${error.message}`, true);
      throw error;
    }
  }
}

/* ------------------------------------------------------------- about card */

function renderFacts(weights) {
  const container = document.getElementById("facts");
  container.innerHTML = "";

  const nWeights = Object.entries(weights.state_dict)
    .filter(([name]) => name.endsWith(".weight"))
    .reduce((sum, [, matrix]) => sum + matrix.length * matrix[0].length, 0);
  const nBiases = Object.entries(weights.state_dict)
    .filter(([name]) => name.endsWith(".bias"))
    .reduce((sum, [, vector]) => sum + vector.length, 0);

  const metrics = weights.metrics ?? {};
  const rows = [
    ["architecture", `10 \u2192 ${weights.hidden_layers.join(" \u2192 ")} \u2192 3`],
    ["activation", "ReLU"],
    ["parameters", `${(nWeights + nBiases).toLocaleString()} (${nWeights.toLocaleString()} weights + ${nBiases.toLocaleString()} biases)`],
    ["training rows", weights.dataset_size ? weights.dataset_size.toLocaleString() : "unknown"],
    ["saved at", weights.saved_at ?? "unknown"],
    ["test within 5%", metrics.within5 !== undefined ? `${(metrics.within5 * 100).toFixed(2)}% on ${metrics.n.toLocaleString()} held-out rows` : "unknown"],
    ["median rel. error", metrics.median !== undefined ? `${(metrics.median * 100).toFixed(3)}%` : "unknown"],
    ["sign accuracy", metrics.sign_accuracy !== undefined ? `${(metrics.sign_accuracy * 100).toFixed(3)}%` : "unknown"],
  ];

  for (const [key, value] of rows) {
    el("dt", {}, container).textContent = key;
    el("dd", {}, container).textContent = value;
  }

  const domain = weights.domain;
  document.getElementById("domain-range").textContent =
    `${formatG(domain.input_min_mag)} \u2026 ${formatG(domain.input_max_mag)}`;
  document.getElementById("domain-detail").textContent =
    `The model only ever saw operands with magnitude in ` +
    `[${formatG(domain.input_min_mag)}, ${formatG(domain.input_max_mag)}] and results strictly inside ` +
    `|result| < ${formatG(domain.result_max_mag)}, never zero. Anything outside that is refused rather than guessed at, ` +
    `exactly as calculator.py does. Numbers are tokenized as [sign, is_zero, log10|value|], ` +
    `the two log10 neurons are standardized, and the output is decoded the same way back.`;
}

/* ------------------------------------------------------------------- main */

async function main() {
  state.weights = weights;

  renderFacts(weights);
  buildDiagram(weights);
  renderReadouts(null);

  // Example buttons.
  const examples = document.getElementById("examples");
  for (const text of EXAMPLES) {
    const button = el("button", { type: "button", class: "chip-btn" }, examples);
    button.textContent = text;
    button.addEventListener("click", () => {
      document.getElementById("expression").value = text;
      run(text);
    });
  }

  document.getElementById("calc-form").addEventListener("submit", (event) => {
    event.preventDefault();
    run(document.getElementById("expression").value);
  });

  // The diagram measures its container, so rebuild it when the layout changes.
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    hideTooltip();
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => buildDiagram(state.weights), 150);
  });

  run(document.getElementById("expression").value);
}

main().catch((error) => {
  setMessage(`failed to start: ${error.message}`, true);
  console.error(error);
});

})();
