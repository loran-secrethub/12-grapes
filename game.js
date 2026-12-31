import {
  FaceLandmarker, HandLandmarker, FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// ---------- SETTINGS: tweak these ----------
const GOAL = 12;
const HEARTS = 3;
const MOUTH_OPEN = 0.05;   // lower = easier to "open" your mouth
const ITEM_SIZE = 95;
const START_SPEED = 230;
const SPEED_UP = 14;       // extra speed per grape eaten
const MAGNET = 0.6;        // how badly rainbows want you
const COMEBACK = 0.3;      // chance that a nudged rainbow returns
const NUDGE_REACH = 110;

const EAT_LINES = [
  "not me 💅",
  "Beh, pareho tayo ng type",
  "it's not you, it's me..."
];
const NUDGE_LINES = ["Ay, muntik na!", "Not today, sis!", "Iwas muna!"];
const GRAPE_LINES = ["CHOMP!"];

// ---------- SETUP ----------
const canvas = document.getElementById("game");
const ctx = canvas.getContext("2d");
const btn = document.getElementById("startBtn");
const W = canvas.width, H = canvas.height;
const isPhone = matchMedia("(pointer: coarse)").matches;

const video = document.createElement("video");
video.muted = true;
video.playsInline = true;
video.style.cssText = "position:fixed;width:1px;height:1px;opacity:0;pointer-events:none";
document.body.append(video);

// Small canvas that gives the camera its pixelated look
const small = document.createElement("canvas");
small.width = 180;
small.height = 320;
const sctx = small.getContext("2d");

const images = {};
let faceAI, handAI, audio;
let state = "title";       // title, ready, countdown, play, win, over
let pixelated = true, debug = false;
let mouth = null, hands = [];
let handSeen = 0, turn = 0;
let items, popups, bag, grapes, hearts, dodged, eatenRainbows;
let spawnT, safeT, marupokT, sadT, stateT = 0;
let lastTime = 0, lastFrame = -1;

const rand = (a, b) => a + Math.random() * (b - a);
const pick = arr => arr[Math.floor(Math.random() * arr.length)];
const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function setState(s) { state = s; stateT = 0; }

function resetGame() {
  items = []; popups = []; bag = [];
  grapes = 0; hearts = HEARTS; dodged = 0; eatenRainbows = 0;
  spawnT = 0; safeT = 0; marupokT = 0; sadT = 0;
}
resetGame();

function loadImage(name) {
  return new Promise(resolve => {
    const img = new Image();
    img.onload = () => { images[name] = img; resolve(); };
    img.onerror = () => {
      console.warn(`Missing assets/${name}.png, using an emoji instead`);
      resolve();
    };
    img.src = `assets/${name}.png`;
    img.src = `assets/${name}.png`;
}

function beep(from, to, length = 0.15, type = "square") {
  if (!audio) return;
  const osc = audio.createOscillator(), gain = audio.createGain();
  const t = audio.currentTime;
  osc.type = type;
  osc.frequency.setValueAtTime(from, t);
  osc.frequency.exponentialRampToValueAtTime(to, t + length);
  gain.gain.setValueAtTime(0.08, t);
  gain.gain.exponentialRampToValueAtTime(0.001, t + length);
  osc.connect(gain).connect(audio.destination);
  osc.start(t);
  osc.stop(t + length);
}

// ---------- CAMERA + TRACKING ----------
async function makeTracker(Tracker, fileset, modelAssetPath, options) {
  const create = delegate => Tracker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath, delegate },
    runningMode: "VIDEO",
    ...options
  });
  try { return await create("GPU"); }
  catch { return await create("CPU"); }
}

btn.addEventListener("click", async () => {
  btn.disabled = true;
  btn.textContent = "LOADING...";
  try {
    if (!navigator.mediaDevices) {
      throw new Error("The camera needs an https link. Open it in Safari or Chrome.");
    }
    audio ??= new AudioContext();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });
    video.srcObject = stream;
    await video.play();

    const fileset = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    const models = "https://storage.googleapis.com/mediapipe-models";
    faceAI = await makeTracker(FaceLandmarker, fileset,
      `${models}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
      { numFaces: 1 });
    handAI = await makeTracker(HandLandmarker, fileset,
      `${models}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
      {
        numHands: 2,
        minHandDetectionConfidence: 0.3,
        minHandPresenceConfidence: 0.3,
        minTrackingConfidence: 0.3
      });

    btn.style.display = "none";
    setState("ready");
  } catch (err) {
    console.error(err);
    btn.disabled = false;
    btn.textContent = "TRY AGAIN";
    alert("Could not start: " + err.message);
  }
});

// Where the cropped video sits on the 9:16 canvas
function videoBox() {
  const scale = Math.max(W / video.videoWidth, H / video.videoHeight);
  const w = video.videoWidth * scale, h = video.videoHeight * scale;
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}

function track() {
  if (!handAI || video.readyState < 2 || video.currentTime === lastFrame) return;
  lastFrame = video.currentTime;
  const now = performance.now();
  const box = videoBox();
  const toCanvas = p => ({
    x: W - (box.x + p.x * box.w),   // mirrored
    y: box.y + p.y * box.h
  });

  // Phones take turns: face on one frame, hands on the next
  turn++;
  const checkFace = !isPhone || turn % 2 === 0;
  const checkHands = !isPhone || turn % 2 === 1;

  if (checkFace) {
    const face = faceAI.detectForVideo(video, now).faceLandmarks[0];
    if (face) {
      const top = toCanvas(face[13]), bottom = toCanvas(face[14]);
      const faceHeight = dist(toCanvas(face[10]), toCanvas(face[152]));
      mouth = {
        x: (top.x + bottom.x) / 2,
        y: (top.y + bottom.y) / 2,
        open: dist(top, bottom) / faceHeight > MOUTH_OPEN,
        r: Math.max(60, faceHeight * 0.2)
      };
    } else {
      mouth = null;
    }
  }

  if (checkHands) {
    const found = handAI.detectForVideo(video, now).landmarks
      .map(hand => [0, 5, 8, 9, 12, 16, 17, 20].map(i => toCanvas(hand[i])));
    if (found.length) {
      hands = found;
      handSeen = now;
    } else if (now - handSeen > 300) {
      hands = [];
    }
  }
}

// ---------- GAME LOGIC ----------
function say(text, x, y, color = "#fff") {
  popups.push({ text, x: clamp(x, 170, W - 170), y, color, life: 1.6 });
}

function spawn(type, comeback = false) {
  const center = mouth ? mouth.x : W / 2;
  const isRainbow = type === "rainbow";
  items.push({
    type, comeback,
    x: isRainbow ? rand(60, W - 60) : clamp(center + rand(-150, 150), 70, W - 70),
    y: -60,
    vx: 0,
    vy: (START_SPEED + grapes * SPEED_UP) * rand(0.9, 1.15),
    rot: 0,
    nudged: false,
    dead: false
  });
}

function spawnNext() {
  if (marupokT > 0) {
    spawn("rainbow");
    spawnT = 0.22;
    return;
  }
  if (!bag.length) {
    // 2 rainbows for every grape
    bag = [pick(["green", "violet"]), "rainbow", "rainbow"]
      .sort(() => Math.random() - 0.5);
  }
  spawn(bag.pop());
  spawnT = Math.max(0.6, 0.95 - grapes * 0.03);
}

function eat(item) {
  item.dead = true;

  if (item.type !== "rainbow") {
    grapes++;
    say(pick(GRAPE_LINES), item.x, item.y - 70, "#b6ff6b");
    beep(300, 700, 0.12);
    if (grapes >= GOAL) {
      setState("win");
      beep(400, 1200, 0.6);
    }
    return;
  }

  hearts--;
  eatenRainbows++;
  safeT = 1.2;
  sadT = 1.4;
  say(pick(EAT_LINES), W / 2, 640, "#ff8ad8");
  beep(400, 80, 0.5, "sawtooth");
  if (hearts <= 0) setState("over");
  else if (hearts === 1) marupokT = 5;
}

function nudge(item, hand) {
  const direction = item.x >= hand.x ? 1 : -1;
  item.nudged = true;
  item.vx = direction * 900;
  item.vy = -350;
  dodged++;
  say(pick(NUDGE_LINES), item.x, item.y - 60, "#7fe8ff");
  beep(700, 250, 0.12);
}

function updatePlay(dt) {
  safeT -= dt;
  marupokT -= dt;
  spawnT -= dt;
  if (spawnT <= 0) spawnNext();

  for (const item of [...items]) {
    item.x += item.vx * dt;
    item.y += item.vy * dt;

    if (item.nudged) {
      item.rot += 12 * dt;
      if (item.x < -80 || item.x > W + 80) {
        item.dead = true;
        if (!item.comeback && Math.random() < COMEBACK) spawn("rainbow", true);
      }
      continue;
    }

    if (item.type === "rainbow") {
      const target = mouth ? mouth.x : W / 2;
      item.x += (target - item.x) * MAGNET * dt;
      const hand = hands.flat().find(p => dist(p, item) < NUDGE_REACH);
      if (hand) { nudge(item, hand); continue; }
    }

    const safe = item.type === "rainbow" && safeT > 0;
    if (mouth?.open && !safe && dist(mouth, item) < mouth.r) {
      eat(item);
      if (state !== "play") break;
    }

    if (!item.dead && item.y > H + 70) {
      item.dead = true;
      if (item.type === "rainbow") dodged++;
    }
  }
  items = items.filter(item => !item.dead);
}

function update(dt) {
  stateT += dt;
  sadT -= dt;
  for (const p of popups) { p.life -= dt; p.y -= 35 * dt; }
  popups = popups.filter(p => p.life > 0);

  if (state === "countdown" && stateT >= 3) setState("play");
  else if (state === "play") updatePlay(dt);
}

// ---------- DRAWING ----------
function text(str, x, y, size = 20, color = "#fff", maxWidth = W - 50) {
  ctx.font = `${size}px "Press Start 2P", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(6, size / 3);
  ctx.strokeStyle = "#1b0b2e";
  ctx.fillStyle = color;

  const lines = [];
  let line = "";
  for (const word of str.split(" ")) {
    const test = line ? line + " " + word : word;
    if (line && ctx.measureText(test).width > maxWidth) {
      lines.push(line);
      line = word;
    } else line = test;
  }
  lines.push(line);

  lines.forEach((l, i) => {
    ctx.strokeText(l, x, y + i * size * 1.6);
    ctx.fillText(l, x, y + i * size * 1.6);
  });
}

const EMOJI = { green: "🍏", violet: "🍇", rainbow: "🌈", sad: "💔" };

function sprite(name, x, y, size, rot = 0) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rot);
  const img = images[name];
  if (img) {
    const scale = size / Math.max(img.width, img.height);
    const w = img.width * scale, h = img.height * scale;
    ctx.drawImage(img, -w / 2, -h / 2, w, h);
  } else {
    ctx.font = `${size * 0.8}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#fff";
    ctx.fillText(EMOJI[name], 0, 0);
  }
  ctx.restore();
}

function drawCamera() {
  ctx.fillStyle = "#2a1245";
  ctx.fillRect(0, 0, W, H);
  if (video.readyState < 2) return;

  const target = pixelated ? sctx : ctx;
  const k = pixelated ? small.width / W : 1;
  const box = videoBox();
  target.save();
  target.translate(W * k, 0);
  target.scale(-k, k);
  target.drawImage(video, box.x, box.y, box.w, box.h);
  target.restore();
  if (pixelated) ctx.drawImage(small, 0, 0, W, H);
}

function shade(alpha) {
  ctx.fillStyle = `rgba(20, 5, 40, ${alpha})`;
  ctx.fillRect(0, 0, W, H);
}

function drawStats(y) {
  text(`Grapes: ${grapes}`, W / 2, y, 18);
  text(`Rainbows na iniwasan: ${dodged}`, W / 2, y + 40, 18);
  text(`Rainbows na kinain: ${eatenRainbows}`, W / 2, y + 80, 18);
  text("Natuto ka ba? Hindi.", W / 2, y + 135, 20, "#ffe45c");
  text("TAP = isa pa!", W / 2, y + 185, 14);
}

function draw() {
  ctx.imageSmoothingEnabled = false;
  drawCamera();

  if (state === "title" || state === "ready") {
    shade(0.45);
    text("12 GRAPES", W / 2, 260, 44, "#c98bff");
    text("Iwas Rainbow Edition", W / 2, 325, 20, "#ffe45c");
    sprite("green", 130, 440, 100);
    sprite("rainbow", W / 2, 440, 120);
    sprite("violet", W - 130, 440, 100);
    if (state === "ready") {
      text("Kainin ang grapes. Iwasan ang rainbow.", W / 2, 560, 18);
      text("TAP TO START", W / 2, 680, 24, "#b6ff6b");
    }
    if (!debug) return;
  }

  for (const item of items) {
    sprite(item.type, item.x, item.y, ITEM_SIZE, item.rot);
  }

  sprite("violet", 60, 150, 55);
  text(`${grapes}/${GOAL}`, 150, 153, 24);
  text("❤️".repeat(hearts) + "💔".repeat(HEARTS - hearts), W - 95, 153, 28);

  if (state === "countdown") {
    text(String(Math.max(1, 3 - Math.floor(stateT))), W / 2, H / 2, 110, "#ffe45c");
  }

  if (state === "play") {
    if (marupokT > 0 && Math.floor(marupokT * 6) % 2 === 0) {
      text("MARUPOK MODE", W / 2, 235, 34, "#ff4fb8");
    }
    if (!mouth) text("Nasaan ka, sis?", W / 2, 800, 22);
    if (sadT > 0) sprite("sad", W / 2, 470, 200 + Math.sin(sadT * 20) * 15);
    for (const p of popups) text(p.text, p.x, p.y, 20, p.color, 330);
  }

  if (state === "over") {
    shade(0.55);
    sprite("sad", W / 2, 310, 190 + Math.sin(stateT * 5) * 10);
    text("bading nganiiii 😭", W / 2, 460, 28, "#ff8ad8");
    drawStats(560);
  }

  if (state === "win") {
    shade(0.4);
    if (stateT < 2.5) {
      text("TRUE LOVE FOUND!", W / 2, 420, 38, "#b6ff6b");
    } else {
      const t = Math.min(1, (stateT - 2.5) / 0.7);
      sprite("rainbow", W / 2, -200 + 530 * t * t, 300);
      if (t === 1) {
        text("Sister, happy new year! 🎆", W / 2, 520, 24, "#ff8ad8");
        drawStats(620);
      }
    }
  }

  if (debug) {
    ctx.lineWidth = 3;
    if (mouth) {
      ctx.strokeStyle = mouth.open ? "lime" : "red";
      ctx.beginPath();
      ctx.arc(mouth.x, mouth.y, mouth.r, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = "cyan";
    for (const p of hands.flat()) ctx.fillRect(p.x - 5, p.y - 5, 10, 10);
  }
}

// ---------- CONTROLS + LOOP ----------
function startRound() {
  const finished = (state === "over" && stateT > 1) || (state === "win" && stateT > 3.2);
  if (state === "ready" || finished) {
    resetGame();
    setState("countdown");
  }
}

canvas.addEventListener("pointerdown", startRound);
window.addEventListener("keydown", e => {
  if (e.code === "KeyP") pixelated = !pixelated;
  if (e.code === "KeyD") debug = !debug;
  if (e.code === "Space" && state !== "title") {
    e.preventDefault();
    startRound();
  }
});

function loop(time) {
  const dt = Math.min((time - lastTime) / 1000, 0.05);
  lastTime = time;
  track();
  update(dt);
  draw();
  requestAnimationFrame(loop);
}

await Promise.all(["green", "violet", "rainbow", "sad"].map(loadImage));
await document.fonts.load('20px "Press Start 2P"').catch(() => {});
requestAnimationFrame(loop);
