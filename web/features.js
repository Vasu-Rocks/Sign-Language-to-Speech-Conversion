// Port of training/features.py. tests/ checks that both give the same numbers.

const N_POINTS = 21;

function normalise(points) {
  const n = points.length;
  let mx = 0, my = 0;
  for (const [x, y] of points) { mx += x / n; my += y / n; }
  let sum = 0;
  for (const [x, y] of points) sum += (x - mx) ** 2 + (y - my) ** 2;
  const scale = Math.max(Math.sqrt(sum / n), 1e-6);
  return points.map(([x, y]) => [(x - mx) / scale, (y - my) / scale]);
}

const meanX = (hand) => hand.reduce((s, p) => s + p[0], 0) / hand.length;

/** hands: 1 or 2 arrays of 21 [x, y] points in PIXELS. Returns 170 numbers. */
export function handsToFeatures(hands) {
  if (!hands.length) throw new Error("at least one hand is required");
  hands = hands.slice(0, 2).sort((a, b) => meanX(a) - meanX(b));
  const empty = Array(N_POINTS * 2).fill(0);
  const together = normalise(hands.flat());
  const shared = [], own = [], present = [];
  for (let i = 0; i < 2; i++) {
    const here = i < hands.length;
    shared.push(...(here ? together.slice(i * N_POINTS, (i + 1) * N_POINTS).flat() : empty));
    own.push(...(here ? normalise(hands[i]).flat() : empty));
    present.push(here ? 1 : 0);
  }
  return [...shared, ...own, ...present];
}

/** Forward pass of the small neural network in model.json. */
function logits(model, input) {
  let x = input;
  model.layers.forEach(({ w, b }, layer) => {
    const last = layer === model.layers.length - 1;
    x = w.map((row, i) => {
      let sum = b[i];
      for (let j = 0; j < row.length; j++) sum += row[j] * x[j];
      return last ? sum : Math.max(0, sum);
    });
  });
  return x;
}

/**
 * mode: "letters", "numbers" or "all". 2 and V are the same handshape in ISL,
 * so the user says which set they are signing.
 */
export function classify(model, hands, mode = "all") {
  const scores = logits(model, handsToFeatures(hands)).map((v, i) => {
    const digit = /\d/.test(model.classes[i]);
    return mode === "all" || digit === (mode === "numbers") ? v : -Infinity;
  });
  const top = Math.max(...scores);
  const exp = scores.map((v) => Math.exp(v - top));
  const best = scores.indexOf(top);
  return { sign: model.classes[best], confidence: 1 / exp.reduce((a, b) => a + b, 0) };
}
