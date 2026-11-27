(function (global) {
"use strict";

/* Neural calculator engine — a faithful JavaScript port of the Python pieces:
 *
 *   tokenizer.py   tokenize_num, tokenize_operator, detokenize_num
 *   helpers.py     tokens_from_vector, standardize_inputs, unstandardize_output
 *   model.py       CalculatorMLP.forward  (Linear/ReLU stack)
 *   calculator.py  parse_expression, validate, domain limits
 *
 * The port is checked against real PyTorch output by web_test_parity.py, which
 * compares every probe in web/reference.json.
 *
 * Every number the network sees or produces is exposed on the returned object
 * so the page can draw the input and output neurons without recomputing
 * anything.
 */

const OPS = { "+": 0, "-": 1, "*": 2, "/": 3, x: 2, X: 2, "\u00d7": 2, "\u00f7": 3 };
const OP_SYMBOLS = ["+", "-", "*", "/"];
const OP_NAMES = ["add", "subtract", "multiply", "divide"];
const TOKENS_PER_NUMBER = 3;
const NUM_OPERATORS = 4;

// A real number: optional sign, digits with optional decimal point, optional
// exponent. Deliberately does NOT accept inf/nan/hex/underscores. Identical to
// calculator.NUMBER; the outer group keeps the operand as a whole match.
const NUMBER = "[+-]?(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?";
const EXPR_RE = new RegExp(
  `^\\s*(${NUMBER})\\s*([+\\-*/xX\u00d7\u00f7])\\s*(${NUMBER})\\s*$`
);

class InputError extends Error {}

/** Parse "5 * 78" -> {a, opIndex, opSymbol, b}. Throws InputError. */
function parseExpression(text) {
  const trimmed = (text ?? "").trim();
  if (!trimmed) throw new InputError("empty input");

  const match = EXPR_RE.exec(trimmed);
  if (!match) {
    const operators = trimmed.match(/[+\-*/xX\u00d7\u00f7]/g);
    if (operators && operators.length > 1) {
      throw new InputError(
        "more than one operation \u2014 the model only handles a single binary operation, e.g. 5 * 78"
      );
    }
    throw new InputError(
      `could not parse ${JSON.stringify(trimmed)} \u2014 expected something like  5 * 78`
    );
  }

  const [, aStr, opSymbol, bStr] = match;
  const a = Number(aStr);
  const b = Number(bStr);
  if (!Number.isFinite(a) || !Number.isFinite(b)) {
    throw new InputError(`could not read numbers from ${JSON.stringify(trimmed)}`);
  }
  return { a, opIndex: OPS[opSymbol], opSymbol, b };
}

/** Check operands and result against the training domain. Returns the true value. */
function validate(a, opIndex, b, domain) {
  const { input_min_mag, input_max_mag, result_min_mag, result_max_mag } = domain;
  const aAbs = Math.abs(a);
  const bAbs = Math.abs(b);

  if (aAbs === 0 || bAbs === 0) {
    throw new InputError(
      "operand is exactly zero \u2014 the training generator never produces zero operands, so the model has never seen one"
    );
  }

  for (const [name, value, magnitude] of [["first", a, aAbs], ["second", b, bAbs]]) {
    if (!(magnitude >= input_min_mag && magnitude <= input_max_mag)) {
      throw new InputError(
        `${name} operand ${formatG(value)} is outside the trained input range ` +
          `[${formatG(input_min_mag)}, ${formatG(input_max_mag)}] ` +
          `(its magnitude is ${magnitude.toExponential(2)})`
      );
    }
  }

  if (opIndex === 3 && b === 0) throw new InputError("division by zero");

  const result = applyOp(opIndex, a, b);
  if (result !== 0 && !(Math.abs(result) > result_min_mag && Math.abs(result) < result_max_mag)) {
    throw new InputError(
      `the true result ${formatG(result)} falls outside the range the generator keeps ` +
        `(${formatG(result_min_mag)} .. ${formatG(result_max_mag)}), so the model was never trained on cases like this`
    );
  }
  if (result === 0) {
    throw new InputError(
      "the true result is exactly zero \u2014 the generator rejects these, so the model has never seen one"
    );
  }
  return result;
}

function applyOp(opIndex, a, b) {
  switch (opIndex) {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    case 3: return a / b;
    default: throw new InputError(`unknown operator index ${opIndex}`);
  }
}

/** tokenizer.tokenize_num: [sign, is_zero, log10|value|]. */
function tokenizeNum(num) {
  if (num === 0) return [1, 1, 0.0];
  const sign = num > 0 ? 1 : 0;
  return [sign, 0, Math.log10(Math.abs(num))];
}

/** tokenizer.tokenize_operator: one-hot over the four operators. */
function tokenizeOperator(opIndex) {
  const tokens = new Array(NUM_OPERATORS).fill(0);
  tokens[opIndex] = 1;
  return tokens;
}

/** calculator.encode: the 10-value input vector. */
function encode(a, opIndex, b) {
  return [...tokenizeNum(a), ...tokenizeOperator(opIndex), ...tokenizeNum(b)];
}

/** helpers.tokens_from_vector: sign and is_zero rounded and clamped to 0/1. */
function tokensFromVector(vector) {
  const tokens = vector.map(Number);
  tokens[0] = Math.max(0, Math.min(1, Math.round(tokens[0])));
  tokens[1] = Math.max(0, Math.min(1, Math.round(tokens[1])));
  return tokens;
}

/** tokenizer.detokenize_num. */
function detokenizeNum(tokens) {
  if (Math.round(tokens[1]) === 1) return 0;
  const sign = Math.round(tokens[0]) === 1 ? 1 : -1;
  return sign * Math.pow(10, tokens[2]);
}

/** helpers.standardize_inputs for a single vector.
 *
 * The 10-wide layout is [A.sign, A.is_zero, A.log, op0..op3, B.sign, B.is_zero, B.log],
 * so the two log neurons live at index 2 and
 * TOKENS_PER_NUMBER + NUM_OPERATORS + 2 = 3 + 4 + 2 = 9.
 */
function standardizeInputs(vector, stats) {
  const x = vector.slice();
  x[2] = (x[2] - stats.mu_in) / stats.sigma_in;
  x[TOKENS_PER_NUMBER + NUM_OPERATORS + 2] = // index 9 — operand B's log
    (x[9] - stats.mu_in) / stats.sigma_in;
  return x;
}

/** helpers.unstandardize_output for a single 3-vector (position 2 is the log). */
function unstandardizeOutput(vector, stats) {
  const y = vector.slice();
  y[2] = y[2] * stats.sigma_out + stats.mu_out;
  return y;
}

function linear(input, weight, bias) {
  // weight is [outFeatures][inFeatures], matching torch.nn.Linear.
  const out = new Array(weight.length);
  for (let o = 0; o < weight.length; o++) {
    const row = weight[o];
    let sum = bias[o];
    for (let i = 0; i < row.length; i++) sum += row[i] * input[i];
    out[o] = sum;
  }
  return out;
}

/** model.CalculatorMLP.forward, keeping every intermediate for the diagram. */
function forward(standardizedInput, weights) {
  const activations = [standardizedInput.slice()];
  const preActivations = [];
  let current = standardizedInput.slice();

  // state_dict keys are network.0, network.2, network.4, ... (Linear/ReLU pairs).
  // There is one Linear per hidden layer plus the output Linear.
  const totalLinearLayers = weights.hidden_layers.length + 1;
  for (let layer = 0; layer < totalLinearLayers; layer++) {
    const weight = weights.state_dict[`network.${layer * 2}.weight`];
    const bias = weights.state_dict[`network.${layer * 2}.bias`];
    const pre = linear(current, weight, bias);
    preActivations.push(pre);
    const isLast = layer === weights.hidden_layers.length;
    current = isLast ? pre : pre.map((v) => Math.max(0, v)); // nn.ReLU
    activations.push(current);
  }

  return { activations, preActivations, output: current };
}

/** Calculate one expression end to end. Throws InputError on out-of-domain input. */
function calculate(text, weights) {
  const { a, opIndex, opSymbol, b } = parseExpression(text);
  const trueValue = validate(a, opIndex, b, weights.domain);

  const inputVector = encode(a, opIndex, b);
  const standardizedInput = standardizeInputs(inputVector, weights.stats);

  const started = performance.now();
  const { activations, preActivations, output } = forward(standardizedInput, weights);
  const elapsedMs = performance.now() - started;

  const rawOutput = unstandardizeOutput(output, weights.stats);
  const predicted = detokenizeNum(tokensFromVector(rawOutput));
  const relError = Math.abs(predicted - trueValue) / Math.abs(trueValue);

  return {
    text: text.trim(),
    a, b, opIndex, opSymbol,
    inputVector,
    standardizedInput,
    activations,
    preActivations,
    rawOutput,
    predicted,
    trueValue,
    relError,
    elapsedMs,
  };
}

/** Verdict wording, matching calculator.format_result's thresholds. */
function verdictFor(relError) {
  if (relError < 1e-12) return { label: "exact", kind: "exact" };
  if (relError < 0.05) return { label: "within 5%", kind: "good" };
  if (relError < 0.5) return { label: "off by more than 5%", kind: "poor" };
  return { label: "badly off", kind: "bad" };
}

/** repr-style formatting so 3 vs 3.0000001 stay distinguishable. */
function formatG(value, digits = 10) {
  if (value === 0) return "0";
  const exponent = Math.floor(Math.log10(Math.abs(value)));
  if (exponent < -4 || exponent >= digits) return value.toExponential(6);
  const decimals = Math.max(0, digits - 1 - exponent);
  return Number(value.toFixed(Math.min(decimals, 100))).toString();
}

/* Published for app.js, which is a classic script and so cannot use import. */
global.CalculatorEngine = {
  OPS, OP_SYMBOLS, OP_NAMES, TOKENS_PER_NUMBER, NUM_OPERATORS,
  InputError, parseExpression, validate, applyOp, tokenizeNum,
  tokenizeOperator, encode, tokensFromVector, detokenizeNum,
  standardizeInputs, unstandardizeOutput, forward, calculate,
  verdictFor, formatG,
};

})(window);
