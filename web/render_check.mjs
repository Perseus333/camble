/* Render test for the web UI.
 *
 * Runs web/app.js against a minimal fake DOM and asserts that it builds the
 * diagram and the readouts correctly: the right number of neurons per layer,
 * one line per weight, input/output values shown, hidden values NOT shown.
 *
 * This is a logic test, not a pixel test -- it verifies the code paths that
 * construct the SVG and the readout lists.
 *
 *   node web/render_check.mjs
 */

import { readFileSync } from "node:fs";
import { createContext, runInContext } from "node:vm";

/* ----------------------------- tiny fake DOM ----------------------------- */

class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...names) { names.forEach((n) => this.set.add(n)); }
  remove(...names) { names.forEach((n) => this.set.delete(n)); }
  toggle(name, on) { if (on === undefined) { this.set.has(name) ? this.set.delete(name) : this.set.add(name); } else if (on) { this.set.add(name); } else { this.set.delete(name); } }
  contains(name) { return this.set.has(name); }
  toString() { return [...this.set].join(" "); }
}

class FakeNode {
  constructor(tag, ns = null) {
    this.tagName = tag;
    this.namespaceURI = ns;
    this.children = [];
    this.attributes = {};
    this.style = {};
    this.dataset = {};
    this.listeners = {};
    this.classList = new FakeClassList();
    this._text = "";
    this._html = "";
    this.hidden = false;
    this.value = "";
    this.parentNode = null;
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  appendChild(child) { this.children.push(child); child.parentNode = this; return child; }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  removeEventListener() {}
  getBoundingClientRect() { return { width: 100, height: 40, left: 0, top: 0, right: 100, bottom: 40 }; }
  // The diagram measures its container to pick a viewBox shape, so the fake
  // container needs real-looking dimensions.
  get clientWidth() { return this._clientWidth ?? 760; }
  get clientHeight() { return this._clientHeight ?? 1100; }
  set clientWidth(v) { this._clientWidth = v; }
  set clientHeight(v) { this._clientHeight = v; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text; }
  set innerHTML(value) { this._html = String(value); if (value === "") this.children = []; }
  get innerHTML() { return this._html; }
  querySelector() { return null; }
  /** Every descendant matching a tag name. */
  findAll(tag) {
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (child.tagName === tag) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }
  find(tag) { return this.findAll(tag)[0] ?? null; }
}

const registry = new Map();

function makeDocument() {
  return {
    createElement: (tag) => new FakeNode(tag),
    createElementNS: (ns, tag) => new FakeNode(tag, ns),
    getElementById: (id) => registry.get(id) ?? null,
    addEventListener: () => {},
  };
}

/* Element ids that index.html provides and app.js looks up. */
const IDS = [
  "tooltip", "net", "input-readout", "output-readout", "facts", "examples",
  "calc-form", "expression", "message", "result", "out-predicted", "out-exact",
  "out-error", "out-verdict", "out-timing", "domain-range", "domain-detail",
  "domain-hint", "go", "calc-card", "net-card", "about-card",
];

for (const id of IDS) registry.set(id, new FakeNode("div"));
registry.get("net").namespaceURI = "http://www.w3.org/2000/svg";
registry.get("expression").value = "5 * 78";

/* ------------------------- load the classic scripts ----------------------- */

/* app.js, engine.js and weights.js are classic scripts sharing one global
 * scope, exactly as the browser loads them from index.html. Evaluate them in
 * that order inside a vm context so this test exercises the real path. */
const sandbox = {
  console,
  window: null,
  document: null,
  performance: globalThis.performance ?? { now: () => Date.now() },
  setTimeout,
};
sandbox.window = sandbox;
sandbox.document = makeDocument();
sandbox.window.addEventListener = () => {};
sandbox.window.innerWidth = 1200;
sandbox.window.innerHeight = 800;

const context = createContext(sandbox);
for (const file of ["weights.js", "engine.js", "app.js"]) {
  const code = readFileSync(new URL(`./${file}`, import.meta.url), "utf8");
  runInContext(code, context, { filename: file });
}

// Let app.js's async main() settle.
await new Promise((resolve) => setTimeout(resolve, 300));

const weights = JSON.parse(readFileSync(new URL("./weights.json", import.meta.url)));

/* ------------------------------- assertions ------------------------------ */

const failures = [];
function check(condition, message) { if (!condition) failures.push(message); }

const svg = registry.get("net");

/* --- diagram structure --- */
const sizes = [weights.input_size, ...weights.hidden_layers, weights.output_size];
const circles = svg.findAll("circle");
const expectedNeurons = sizes.reduce((a, b) => a + b, 0);
check(
  circles.length === expectedNeurons,
  `expected ${expectedNeurons} neurons, drew ${circles.length}`
);

const lines = svg.findAll("line");
const expectedWeights = Object.entries(weights.state_dict)
  .filter(([name]) => name.endsWith(".weight"))
  .reduce((sum, [, matrix]) => sum + matrix.length * matrix[0].length, 0);

// The first layer (10*64 = 640) is always drawn in full; deeper layers drop
// their weakest weights so the diagram stays readable. Pin the *reason* rather
// than a magic number: most of the first layer present, all of it bounded by
// the real weight count, and the hidden layers still substantially drawn.
const firstLayerWeights = weights.input_size * weights.hidden_layers[0];
check(
  lines.length >= firstLayerWeights,
  `expected the full first layer (${firstLayerWeights} lines) at minimum, drew ${lines.length}`
);
check(
  lines.length <= expectedWeights,
  `drew more lines (${lines.length}) than there are weights (${expectedWeights})`
);
check(
  lines.length >= expectedWeights * 0.2,
  `diagram looks too sparse: only ${lines.length} of ${expectedWeights} weights drawn ` +
    `(${((100 * lines.length) / expectedWeights).toFixed(1)}%)`
);

/* --- the diagram fills a tall container (the point of the layout) --- */
const viewBox = (svg.getAttribute("viewBox") ?? "").split(/\s+/).map(Number);
const [, , vbWidth, vbHeight] = viewBox;
check(
  Number.isFinite(vbWidth) && Number.isFinite(vbHeight) && vbWidth > 0 && vbHeight > 0,
  `viewBox should be four positive numbers, got "${svg.getAttribute("viewBox")}"`
);
// The container is 760x1100 (taller than wide), so the viewBox must be too.
check(
  vbHeight > vbWidth,
  `tall container (760x1100) should give a tall viewBox, got ${vbWidth}x${vbHeight}`
);

/* --- input/output values shown, hidden values not --- */
const texts = svg.findAll("text").map((t) => t.textContent);

const inputShown = texts.filter((t) => /^-?\d/.test(t));
check(
  inputShown.length >= weights.input_size + weights.output_size,
  `expected input+output neuron values to be printed, found ${inputShown.length} numeric labels`
);

// Hidden activations must never be printed as numbers. The only numbers in the
// diagram should belong to input (10) and output (3) neurons.
check(
  inputShown.length === weights.input_size + weights.output_size,
  `expected exactly ${weights.input_size + weights.output_size} numeric labels ` +
    `(inputs + outputs only, no hidden), found ${inputShown.length}`
);

/* --- readout lists --- */
const inputChips = registry.get("input-readout").findAll("li");
const outputChips = registry.get("output-readout").findAll("li");
check(inputChips.length === 10, `expected 10 input chips, found ${inputChips.length}`);
check(outputChips.length === 3, `expected 3 output chips, found ${outputChips.length}`);

const inputValues = inputChips.map((li) => li.find("span").textContent);
check(
  inputValues.every((v) => v && v !== "\u2014"),
  `input chips should carry values, got ${JSON.stringify(inputValues)}`
);
const outputValues = outputChips.map((li) => li.find("span").textContent);
check(
  outputValues.every((v) => v && v !== "\u2014"),
  `output chips should carry values, got ${JSON.stringify(outputValues)}`
);

/* --- the result panel --- */
const predicted = registry.get("out-predicted").textContent;
check(predicted && predicted !== "\u2014", "predicted result was not rendered");
check(
  Math.abs(Number(predicted) - 391.7699) < 0.01,
  `5 * 78 should predict ~391.77, panel says ${predicted}`
);
check(
  registry.get("out-verdict").textContent === "within 5%",
  `expected verdict "within 5%", got "${registry.get("out-verdict").textContent}"`
);

/* --------------------------------- report -------------------------------- */
console.log(`neurons drawn      : ${circles.length} (expected ${expectedNeurons})`);
console.log(`weight lines drawn : ${lines.length} of ${expectedWeights}`);
console.log(`viewBox            : ${vbWidth} x ${vbHeight} (container 760 x 1100)`);
console.log(`numeric labels     : ${inputShown.length} (inputs+outputs=${weights.input_size + weights.output_size}, hidden=0)`);
console.log(`predicted 5 * 78   : ${predicted}`);

if (failures.length) {
  console.log(`\nFAILED — ${failures.length} problem(s):`);
  for (const line of failures) console.log(`  ${line}`);
  process.exit(1);
}
console.log("\nPASS — diagram and readouts built correctly.");
