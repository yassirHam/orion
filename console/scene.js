const $ = (q) => document.querySelector(q);
const canvas = $("#world"),
  ctx = canvas.getContext("2d");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (n, min = 0, max = 1) => Math.min(max, Math.max(min, n));
let audio;
$("#sound").onclick = async () => {
  if (!audio) {
    audio = new AudioContext();
    const volume = audio.createGain();
    volume.gain.value = 0.023;
    volume.connect(audio.destination);
    for (const freq of [110, 164.81, 220.3]) {
      const tone = audio.createOscillator();
      tone.frequency.value = freq;
      tone.connect(volume);
      tone.start();
    }
    await audio.resume();
  } else if (audio.state === "running") await audio.suspend();
  else await audio.resume();
  $("#sound").textContent =
    "Sound " + (audio.state === "running" ? "on" : "off");
};

const pages = [$(".intro"), ...document.querySelectorAll("article")];
const links = [...document.querySelectorAll(".steps a")];
const next = $(".next");
const pin = $(".pin");
let w,
  h,
  ratio,
  progress = 0,
  angle = 0,
  tilt = 0,
  px = 0,
  py = 0,
  drag,
  active = -1;
let frame = 0,
  last = 0,
  time = 0,
  visible = true,
  turn = 0,
  lean = 0;
function resize() {
  w = pin.clientWidth;
  h = pin.clientHeight;
  ratio = Math.min(devicePixelRatio, 2, 2560 / w);
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  progress = clamp(scrollY / h, 0, 3);
  request();
}
function request() {
  if (!frame && visible) frame = requestAnimationFrame(render);
}
function chapter(index) {
  active = index;
  links.forEach((a, i) => {
    if (i === index) a.setAttribute("aria-current", "step");
    else a.removeAttribute("aria-current");
    pages[i].inert = i !== index;
  });
  next.href = links[index + 1]?.hash || "#workspace";
  next.textContent =
    ["Explore", "Score", "Decision", "Vision lab"][index] + " ↓";
  next.inert = !index;
}
function render(now) {
  frame = 0;
  const dt = Math.min(0.06, (now - last) / 1000);
  last = now;
  const still = reduced.matches;
  if (!still) time += dt;
  const target = clamp(scrollY / h, 0, 3);
  const ease = still ? 1 : 1 - Math.exp(-dt * 10);
  progress += (target - progress) * ease;
  if (Math.abs(progress - target) < 0.001) progress = target;
  turn += (angle + px * 0.32 - turn) * ease;
  lean += (tilt + py * 0.21 - lean) * ease;
  const p = still ? Math.round(progress) : progress;
  if (active !== Math.round(p)) chapter(Math.round(p));
  if (previous !== p) {
    previous = p;
    pages.forEach((el, i) => {
      const d = i - p;
      const alpha = clamp(1.24 - Math.abs(d) * 2.48);
      el.style.opacity = alpha;
      el.style.transform = "translateY(" + d * 12 + "vh)";
    });
    next.style.opacity = clamp(p * 2 - 1);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.save();
  draw(p, time, turn, lean);
  ctx.restore();
  if (!still) request();
}
let previous = -1;
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = [e.clientX, e.clientY, angle, tilt];
};
canvas.onpointermove = (e) => {
  if (drag) {
    angle = drag[2] + (e.clientX - drag[0]) * 0.009;
    tilt = clamp(drag[3] + (e.clientY - drag[1]) * 0.004, -0.32, 0.32);
  } else if (!reduced.matches) {
    px = e.clientX / w - 0.65;
    py = e.clientY / h - 0.5;
  }
  request();
};
canvas.onlostpointercapture = () => (drag = null);
canvas.onpointerleave = () => {
  px = py = 0;
  request();
};
$("#reset").onclick = () => {
  angle = tilt = px = py = 0;
  iris.value = iris.defaultValue;
  request();
};
function go(i) {
  scrollTo({
    top: clamp(i, 0, 4) * h,
    behavior: reduced.matches ? "instant" : "smooth",
  });
}
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target !== canvas) return;
  const dir = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 1, ArrowUp: -1 }[
    e.key
  ];
  if (!dir) return;
  e.preventDefault();
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") angle += dir * 0.24;
  else tilt = clamp(tilt + dir * 0.1, -0.32, 0.32);
  request();
});
addEventListener("scroll", request, { passive: true });
addEventListener("resize", resize);
reduced.onchange = () => {
  px = py = 0;
  request();
};
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  if (visible) request();
}).observe(pin);
const c = ctx;
function stroke(points, color, width = 1) {
  c.beginPath();
  for (const [x, y] of points) c.lineTo(x, y);
  c.strokeStyle = color;
  c.lineWidth = width;
  c.stroke();
}
function gradient(g, ...colors) {
  colors.forEach((color, i) => g.addColorStop(i / (colors.length - 1), color));
  return g;
}

const pi = Math.PI;
const photos = {};
for (const name of ["scratch", "good"]) {
  const image = (photos[name] = new Image());
  image.onload = request;
  image.src = name + ".png";
}
const iris = $(".aperture input");
iris.oninput = request;
let opening = Number(iris.value);
function circle(r, fill, x = 0, y = 0) {
  c.fillStyle = fill;
  c.beginPath();
  c.arc(x, y, r, 0, 2 * pi);
  c.fill();
}
function metal(...colors) {
  return gradient(c.createConicGradient(0.48, 0, 0), ...colors);
}
function face(t, rotation, open) {
  const steel = metal(
    "#888989",
    "#383838",
    "#fdfdfa",
    "#aba9a6",
    "#6c6b69",
    "#fff",
    "#a8a9a7",
    "#4a4b4a",
    "#eee",
    "#888989",
  );
  const dark = metal(
    "#151514",
    "#484845",
    "#131416",
    "#565554",
    "#202021",
    "#080808",
    "#454444",
    "#151514",
  );
  circle(218, steel);
  circle(216, "#1b1b1b");
  circle(212, dark);
  circle(205, steel);
  circle(203, dark);
  c.save();
  c.rotate(rotation);
  for (let i = 0; i < 180; i++) {
    c.rotate(pi / 90);
    stroke(
      [
        [0, -206],
        [0, i % 5 ? -209 : -212],
      ],
      "#eee",
      1,
    );
  }
  c.fillStyle = "#ef4a15";
  c.fillRect(-5, -207, 10, 19);
  c.font = "bold 12px Plex,monospace";
  c.textAlign = "center";
  for (const label of [
    "O R I O N   •   M A C H I N E   V I S I O N",
    "S U R F A C E   I N S P E C T I O N",
  ]) {
    c.rotate(pi);
    c.save();
    c.rotate(-label.length * 0.025);
    c.fillStyle = "#f4f3ef";
    for (const char of label) {
      c.fillText(char, 0, -181);
      c.rotate(0.05);
    }
    c.restore();
  }
  c.restore();
  circle(173, "#070708");
  for (let r = 170; r >= 147; r -= 3) {
    circle(r, dark);
    circle(r - 1.5, "#111");
  }
  circle(145, steel);
  circle(143, "#08090a");
  opening += (Number(iris.value) - opening) * (reduced.matches ? 1 : 0.17);
  const radius = opening + (135 - opening) * open;
  c.save();
  c.beginPath();
  c.arc(0, 0, 140, 0, 2 * pi);
  c.clip();
  c.rotate(0.45 * open + rotation * 0.4);
  for (let i = 0; i < 12; i++) {
    c.rotate(pi / 6);
    const x = radius * 0.32;
    stroke(
      [
        [x, -radius],
        [150, -145],
        [150, -45],
        [x, -radius + 12],
        [-x, -radius],
      ],
      "#050708",
      1.4,
    );
    c.fillStyle = gradient(
      c.createLinearGradient(-x, -radius, 130, -55),
      "#1e2022",
      "#575655",
      "#111",
    );
    c.fill();
  }
  c.restore();
  circle(radius + 1, "#0d1013");
  const light = 17 * Math.sin(t * 0.64) + 15 * Math.sin(rotation);
  c.save();
  c.beginPath();
  c.arc(0, 0, radius, 0, 2 * pi);
  c.clip();
  c.scale(radius / 100, radius / 100);
  c.rotate(0.27 + Math.sin(rotation) * 0.34);
  circle(
    100,
    gradient(
      c.createRadialGradient(light, -7, 0, 0, 0, 100),
      "#06070a",
      "#10151b",
      "#08272d",
      "#154552",
      "#091118",
      "#290f0a",
      "#0c1014",
    ),
  );
  for (let i = 0; i < 5; i++) {
    c.beginPath();
    c.arc(light * 0.26, 0, 52 + i * 10, 0, 2 * pi);
    c.strokeStyle = [
      "#82fff329",
      "#0b1c2680",
      "#75b6ca35",
      "#ffc59040",
      "#fb823c77",
    ][i];
    c.lineWidth = 1.2;
    c.stroke();
  }
  circle(
    39,
    gradient(
      c.createRadialGradient(0, 0, 0, 0, 0, 39),
      "#020304",
      "#070b15",
      "#132a39",
    ),
    light * 0.25,
    0,
  );
  // Moving reflections from two curved studio lights on the coated front element.
  for (const side of [1, -1]) {
    c.rotate(pi);
    const highlight = gradient(
      c.createLinearGradient(0, -99, 0, -18),
      side === 1 ? "#ff6313" : "#b1eeff",
      "#ffffff33",
      "#ffffff00",
    );
    c.fillStyle = highlight;
    c.beginPath();
    c.ellipse(light, -72, 91, 49, 0, 0, pi * 2);
    c.fill();
    c.strokeStyle = side === 1 ? "#ff9b62" : "#d8fcff";
    c.lineWidth = 2;
    c.beginPath();
    c.arc(0, 0, 82, 4.06, 4.95);
    c.stroke();
  }
  c.rotate(-0.8);
  c.fillStyle = gradient(
    c.createLinearGradient(0, -80, 0, 20),
    "#ffffffa8",
    "#abdbff00",
  );
  c.fillRect(-38 + light, -83, 29, 78);
  c.fillRect(-6 + light, -83, 7, 78);
  circle(10, "#e3faff5a", light + 35, 20);
  circle(4, "#fff9", light + 42, 24);
  c.restore();
}
function draw(p, t, a, b) {
  const scale = Math.min(w / 1270, h / 785, 1.9);
  c.translate(w * 0.708, h * 0.48);
  c.scale(scale, scale);
  const open = clamp(p),
    zoom = clamp(p - 1);
  const rotation = 0.12 * Math.sin(t * 0.5) + a + p * 1.4;
  const name = document.body.dataset.sample || "scratch";
  const sample = photos[name];
  const tilt = 0.58 * (1 - open) + 0.15 * Math.sin(a) + b;
  const radius = 267;
  for (let i = -1; i <= 1; i += 2)
    for (let j = -1; j <= 1; j += 2) {
      stroke(
        [
          [i * radius, j * (radius - 30)],
          [i * radius, j * radius],
          [i * (radius - 30), j * radius],
        ],
        "#615f58",
        1.5,
      );
    }
  for (let i = -24; i <= 24; i++) {
    stroke(
      [
        [293, i * 10],
        [i % 5 ? 300 : 307, i * 10],
      ],
      "#84817c",
      1,
    );
  }
  const indicator = clamp((opening - 40) / 78) * (1 - open) + open;
  const height = 240 - 480 * indicator;
  stroke(
    [
      [279, height],
      [312, height],
    ],
    "#d8420c",
    2.5,
  );
  c.fillStyle = "#d8420c";
  c.fillRect(279, height - 3, 6, 6);
  c.save();
  c.translate(0, 253);
  c.scale(1, 0.125);
  circle(
    245,
    gradient(
      c.createRadialGradient(0, 0, 1, 0, 0, 245),
      "#14100950",
      "#221b101a",
      "#25190300",
    ),
  );
  c.restore();
  c.translate(0, Math.sin(t * 1.2) * 5 * (1 - open));
  c.rotate(-0.35 * (1 - open));
  const dx = Math.sin(tilt),
    dy = -0.21 * (1 - open);
  // Project the barrel along the optical axis, back to front.
  c.translate(-dx * 80, -dy * 80);
  c.scale(Math.cos(tilt), 1);
  const shell = gradient(
    c.createLinearGradient(0, -213, 0, 213),
    "#151513",
    "#c4c4c2",
    "#5c5c5b",
    "#171718",
    "#09090a",
    "#252526",
    "#454547",
    "#0a0a0a",
  );
  for (let z = 0; z < 166; z += 2) {
    const r = z < 35 ? 165 : z < 78 ? 189 : z < 94 ? 185 : z < 142 ? 214 : 218;
    circle(
      r,
      z === 36 || z === 78 || z === 142
        ? "#eee"
        : z > 78 && z < 88
          ? "#ff500e"
          : shell,
      dx * z,
      dy * z,
    );
  }
  for (let i = -68; i <= 68; i++) {
    const x = -214 * Math.cos(i * 0.021),
      y = 214 * Math.sin(i * 0.021);
    stroke(
      [
        [x + dx * 95, y + dy * 95],
        [x + dx * 140, y + dy * 140],
      ],
      "#0009",
      2,
    );
  }
  c.translate(dx * 166, dy * 166);
  face(t, rotation, open);
  if (open > 0) {
    c.save();
    const r = 134 * open;
    c.beginPath();
    c.arc(0, 0, r, 0, pi * 2);
    c.clip();
    const size = 275 + 100 * zoom;
    c.imageSmoothingEnabled = false;
    if (sample.naturalWidth)
      c.drawImage(sample, -size / 2, -size / 2, size, size);
    const scan = -18 + 100 * Math.sin(t * 1.8) * (1 - zoom);
    c.globalAlpha = 1 - zoom;
    c.fillStyle = gradient(
      c.createLinearGradient(0, scan - 60, 0, scan),
      "#ff571000",
      "#ff57105c",
    );
    c.fillRect(-150, scan - 60, 300, 60);
    stroke(
      [
        [-150, scan],
        [150, scan],
      ],
      "#ff5813",
      2,
    );
    c.restore();
    const score = Number(document.body.dataset.score);
    if (zoom && Number.isFinite(score)) {
      c.beginPath();
      c.arc(0, 0, 141, -pi / 2, -pi / 2 + 2 * pi * score * zoom);
      c.strokeStyle = "#ff5919";
      c.lineWidth = 7;
      c.stroke();
      const marker = 2 * pi * Number(document.body.dataset.threshold) - pi / 2;
      c.save();
      c.rotate(marker);
      stroke(
        [
          [130, 0],
          [156, 0],
        ],
        "#fff",
        6,
      );
      stroke(
        [
          [130, 0],
          [156, 0],
        ],
        "#151410",
        3,
      );
      c.restore();
    }

  }
}
document.addEventListener("classified", request);
resize();
