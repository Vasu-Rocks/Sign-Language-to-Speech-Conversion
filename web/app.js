import { FilesetResolver, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
import { classify } from "./features.js";
import { Composer, HoldDetector, speakable } from "./composer.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const COLOURS = ["#ffb545", "#5fd6c4"];
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), stage = $("stage");
const ctx = canvas.getContext("2d");

const composer = new Composer();
const hold = new HoldDetector();
const state = { mode: "letters", activity: "write", target: null, done: 0, stream: null, busy: false };
let landmarker, runningMode, model, signs;

const getJson = async (url) => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  return response.json();
};
const dataReady = Promise.all([getJson("model.json"), getJson("signs.json")]).then(([m, s]) => {
  [model, signs] = [m, s];
  drawGuide();
});
dataReady.catch((error) => setStatus(`${error.message}. Reload the page to try again.`));

// ---------- hand tracking ----------

async function loadLandmarker(mode) {
  if (!landmarker) {
    const files = await FilesetResolver.forVisionTasks(WASM);
    const create = (delegate) => HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: "hand_landmarker.task", delegate },
      numHands: 2,
      runningMode: mode,
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.3,
    });
    landmarker = await create("GPU").catch(() => create("CPU"));
    runningMode = mode;
  }
  if (runningMode !== mode) {
    await landmarker.setOptions({ runningMode: mode });
    runningMode = mode;
  }
}

const toPixels = (result, width, height) =>
  result.landmarks.map((hand) => hand.map((p) => [p.x * width, p.y * height]));

function drawHands(hands) {
  ctx.lineWidth = Math.max(2, canvas.width / 200);
  hands.forEach((hand, i) => {
    ctx.strokeStyle = COLOURS[i];
    ctx.beginPath();
    for (const [a, b] of BONES) { ctx.moveTo(...hand[a]); ctx.lineTo(...hand[b]); }
    ctx.stroke();
  });
}

// ---------- camera ----------

async function startCamera() {
  if (state.busy) return;
  state.busy = true;
  $("start").disabled = true;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("intro").hidden = false;
  $("reading").hidden = $("restart").hidden = true;
  setStatus("Loading the hand tracker (about 20 MB the first time)…");
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot open a camera here");
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } } });
    await dataReady;
    await loadLandmarker("VIDEO");
    video.srcObject = state.stream;
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    stage.classList.add("mirrored");
    video.hidden = false;
    $("intro").hidden = true;
    $("reading").hidden = $("stop").hidden = false;
    hold.reset();
    requestAnimationFrame(onFrame);
  } catch (error) {
    stopCamera();
    setStatus(error.name === "NotAllowedError"
      ? "Camera access is blocked. Allow it in your browser's site settings, or use a photo."
      : error.name === "NotFoundError"
        ? "No camera found. You can use a photo instead."
        : `${error.message}. You can try again or use a photo.`);
  } finally {
    state.busy = false;
    $("start").disabled = false;
  }
}

function stopCamera() {
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("intro").hidden = false;
  $("reading").hidden = $("stop").hidden = true;
  setStatus("Camera is off.");
}

let lastFrameTime = -1;
function onFrame(now) {
  if (!state.stream) return;
  if (video.currentTime !== lastFrameTime) {
    lastFrameTime = video.currentTime;
    const hands = toPixels(landmarker.detectForVideo(video, now), canvas.width, canvas.height);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawHands(hands);
    handleGuess(hands.length ? classify(model, hands, state.mode) : null, now);
  }
  requestAnimationFrame(onFrame);
}

function handleGuess(guess, now) {
  const { sign, progress, typed } = hold.update(guess, now);
  $("sign").textContent = sign ?? "";
  $("hint").textContent = sign ? "" : guess ? "Not sure yet, adjust your hands" : "Show your hands";
  $("hold").style.width = `${progress * 100}%`;
  if (state.activity === "practise") {
    if (typed) checkPractice(typed);
    return;
  }
  if (typed) composer.type(typed);
  const word = composer.handsVisible(guess !== null, now);
  if (word && $("autospeak").checked) speak(word);
  if (typed || word) showText();
}

// ---------- photo ----------

async function readPhoto(file) {
  if (!file || state.busy) return;
  state.busy = true;
  if (state.stream) stopCamera();
  $("intro").hidden = false;
  setStatus("Reading the photo…");
  try {
    const image = await createImageBitmap(file);
    await dataReady;
    await loadLandmarker("IMAGE");
    const shrink = Math.min(1, 1280 / Math.max(image.width, image.height));
    canvas.width = Math.round(image.width * shrink);
    canvas.height = Math.round(image.height * shrink);
    stage.classList.remove("mirrored");
    video.hidden = true;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const hands = toPixels(landmarker.detect(canvas), canvas.width, canvas.height);
    drawHands(hands);
    $("intro").hidden = true;
    $("reading").hidden = false;
    $("hold").style.width = "0";
    if (!hands.length) {
      $("sign").textContent = "";
      $("hint").textContent = "No hand found. Try a clearer photo.";
    } else {
      const { sign, confidence } = classify(model, hands, state.mode);
      $("sign").textContent = sign;
      $("hint").textContent = `${Math.round(confidence * 100)}% confident`;
      if (state.activity === "practise") checkPractice(sign);
      else { composer.type(sign); showText(); }
    }
    $("restart").hidden = false;
  } catch (error) {
    setStatus(`Could not read that photo: ${error.message}`);
  } finally {
    state.busy = false;
  }
}

// ---------- text and speech ----------

function showText() { $("text").textContent = composer.text; }

function speak(text) {
  if (!text.trim() || !("speechSynthesis" in window)) return;
  const utterance = new SpeechSynthesisUtterance(speakable(text));
  utterance.lang = "en-IN";
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
}

// ---------- practice ----------

const modeSigns = () => Object.keys(signs).filter((s) => /\d/.test(s) === (state.mode === "numbers"));

function nextTarget() {
  if (!signs) return;
  const choices = modeSigns().filter((s) => s !== state.target);
  state.target = choices[Math.floor(Math.random() * choices.length)];
  $("target").textContent = state.target;
  $("target-drawing").replaceChildren(drawing(state.target));
}

function checkPractice(sign) {
  if (sign === state.target) {
    state.done += 1;
    $("feedback").textContent = `Correct, that was ${sign}. Now the next one.`;
    nextTarget();
  } else {
    $("feedback").textContent = `That looked like ${sign}. Try again.`;
  }
  $("score").textContent = `${state.done} correct`;
}

// ---------- sign guide ----------

function drawing(sign) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("class", "hand");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Hand position for ${sign}`);
  signs[sign].forEach((hand, i) => {
    const path = document.createElementNS(NS, "path");
    path.setAttribute("d", BONES.map(([a, b]) => `M${hand[a]}L${hand[b]}`).join(""));
    path.setAttribute("stroke", COLOURS[i]);
    svg.append(path);
  });
  return svg;
}

function drawGuide() {
  $("guide").replaceChildren(...modeSigns().map((sign) => {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    caption.textContent = sign;
    figure.append(drawing(sign), caption);
    return figure;
  }));
}

// ---------- controls ----------

function setStatus(message) { $("status").textContent = message; }

function choose(attribute, value) {
  state[attribute] = value;
  document.querySelectorAll(`[data-${attribute}]`).forEach((button) =>
    button.setAttribute("aria-pressed", String(button.dataset[attribute] === value)));
  hold.reset();
  $("write").hidden = state.activity !== "write";
  $("practise").hidden = state.activity !== "practise";
  if (signs) drawGuide();
  if (state.activity === "practise") { $("feedback").textContent = ""; nextTarget(); }
}

document.querySelectorAll("[data-activity]").forEach((b) =>
  b.addEventListener("click", () => choose("activity", b.dataset.activity)));
document.querySelectorAll("[data-mode]").forEach((b) =>
  b.addEventListener("click", () => choose("mode", b.dataset.mode)));
$("start").addEventListener("click", startCamera);
$("restart").addEventListener("click", startCamera);
$("stop").addEventListener("click", stopCamera);
$("photo").addEventListener("change", (e) => { readPhoto(e.target.files[0]); e.target.value = ""; });
$("speak").addEventListener("click", () => speak(composer.text));
$("space").addEventListener("click", () => { composer.space(); showText(); });
$("backspace").addEventListener("click", () => { composer.backspace(); showText(); });
$("clear").addEventListener("click", () => { composer.clear(); showText(); });
$("skip").addEventListener("click", nextTarget);
