import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { classify, handsToFeatures } from "../web/features.js";
import { Composer, HoldDetector, HOLD_MS, SPACE_MS, speakable } from "../web/composer.js";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const cases = read("fixture.json"), model = read("../web/model.json"), signs = read("../web/signs.json");
const sure = (sign) => ({ sign, confidence: 0.95 });

test("JavaScript features match Python", () => {
  for (const { sign, hands, features } of cases) {
    handsToFeatures(hands).forEach((v, i) =>
      assert.ok(Math.abs(v - features[i]) < 1e-5, `${sign} feature ${i}`));
  }
});

test("every sign is classified correctly in its mode", () => {
  for (const { sign, hands } of cases) {
    const guess = classify(model, hands, /\d/.test(sign) ? "numbers" : "letters");
    assert.equal(guess.sign, sign);
    assert.ok(guess.confidence > 0 && guess.confidence <= 1);
  }
});

test("the guide covers every sign the model knows", () => {
  assert.deepEqual(Object.keys(signs).sort(), [...model.classes].sort());
});

test("a held sign is typed once, and again only after a release", () => {
  const hold = new HoldDetector();
  assert.equal(hold.update(sure("A"), 0).typed, null);
  assert.equal(hold.update(sure("A"), HOLD_MS - 1).typed, null);
  assert.equal(hold.update(sure("A"), HOLD_MS).typed, "A");
  assert.equal(hold.update(sure("A"), HOLD_MS * 3).typed, null);
  hold.update(null, 4000);
  hold.update(sure("A"), 4100);
  assert.equal(hold.update(sure("A"), 4100 + HOLD_MS).typed, "A");
});

test("a brief flicker does not restart the hold", () => {
  const hold = new HoldDetector();
  hold.update(sure("A"), 0);
  hold.update(sure("A"), 500);
  hold.update(sure("B"), 550);
  assert.equal(hold.update(sure("A"), HOLD_MS).typed, "A");
});

test("unsure guesses are never typed", () => {
  const hold = new HoldDetector();
  hold.update({ sign: "A", confidence: 0.3 }, 0);
  assert.equal(hold.update({ sign: "A", confidence: 0.3 }, 5000).typed, null);
});

test("lowering the hands ends the word once", () => {
  const text = new Composer();
  text.type("H"); text.type("I");
  assert.equal(text.handsVisible(false, 0), null);
  assert.equal(text.handsVisible(false, SPACE_MS), "HI");
  assert.equal(text.handsVisible(false, SPACE_MS * 3), null);
  assert.equal(text.text, "HI ");
  text.backspace(); text.backspace();
  assert.equal(text.text, "H");
  assert.equal(speakable(" HI "), "hi");
});
