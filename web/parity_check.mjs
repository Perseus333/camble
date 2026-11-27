/* Node-side harness for the parity test: loads the classic scripts and prints JSON.
 *
 * engine.js is a classic script that publishes window.CalculatorEngine rather
 * than an ES module (see web_export.py for why). It is therefore evaluated in a
 * vm context with a minimal window, which also exercises the same global-publish
 * path the browser uses.
 */
import { readFileSync } from "node:fs";
import { createContext, runInContext } from "node:vm";

const context = createContext({
  window: {},
  console,
  performance: globalThis.performance ?? { now: () => Date.now() },
});
context.window.window = context.window;

runInContext(readFileSync(new URL("./engine.js", import.meta.url), "utf8"), context, {
  filename: "engine.js",
});

const { calculate } = context.window.CalculatorEngine;
if (typeof calculate !== "function") {
  throw new Error("engine.js did not publish CalculatorEngine.calculate");
}

const weights = JSON.parse(readFileSync(new URL("./weights.json", import.meta.url)));
const reference = JSON.parse(readFileSync(new URL("./reference.json", import.meta.url)));

const tests = reference.tests.map((probe) => {
  const result = calculate(probe.expression, weights);
  return {
    expression: probe.expression,
    input_vector: result.inputVector,
    standardized_input: result.standardizedInput,
    raw_output: result.rawOutput,
    predicted: result.predicted,
    rel_error: result.relError,
  };
});

const rejected = [];
for (const probe of reference.rejected) {
  try {
    calculate(probe.expression, weights);
  } catch (error) {
    rejected.push(probe.expression);
  }
}

process.stdout.write(JSON.stringify({ tests, rejected }));
