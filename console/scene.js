import * as T from "./three.module.min.js";
const $ = (q) => document.querySelector(q),
  canvas = $("#world"),
  title = $("h1"),
  deck = $(".deck"),
  front = $("#front"),
  orion = true;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const slider = $(".controls input"),
  reset = $("#reset");
let x = 0,
  y = 0,
  px = 0,
  py = 0,
  drag = null;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
slider.oninput = () => {
  $("output").value = (slider.value / 100).toFixed(2);
};
reset.onclick = () => {
  x = y = px = py = 0;
};
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = [e.clientX, e.clientY];
};
canvas.onpointermove = (e) => {
  if (drag) {
    y += (e.clientX - drag[0]) * 0.009;
    x += (e.clientY - drag[1]) * 0.009;
    drag = [e.clientX, e.clientY];
  } else if (!reduced.matches) {
    px = e.clientX / innerWidth - 0.5;
    py = e.clientY / innerHeight - 0.5;
  }
};
canvas.onlostpointercapture = () => (drag = null);
canvas.onpointerleave = () => {
  px = py = 0;
};
canvas.tabIndex = 0;
canvas.removeAttribute("aria-hidden");
canvas.setAttribute(
  "aria-label",
  "Rotate glass sculpture with left and right arrows",
);
canvas.onkeydown = (e) => {
  if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
    y += e.key === "ArrowRight" ? 0.25 : -0.25;
    e.preventDefault();
  }
};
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
// Project the grid onto a cylinder. The same texture feeds the background and glass pass.
function backdrop(w, h) {
  const image = document.createElement("canvas");
  image.width = w;
  image.height = h;
  const c = image.getContext("2d");
  c.translate(w / 2, h / 2);
  const g = c.createRadialGradient(0, 0, 0, 0, 0, Math.max(w * 0.64, h * 0.58));
  g.addColorStop(0, orion ? "#46319e" : "#065487");
  g.addColorStop(0.46, orion ? "#1b103d" : "#041829");
  g.addColorStop(1, "#020307");
  c.fillStyle = g;
  c.fillRect(-w / 2, -h / 2, w, h);
  const radius = Math.max(w * 0.57, h * 0.68),
    step = radius / 8;
  const warp = (t) => radius * Math.tan(t / 8),
    z = (t) => 1 / Math.cos(t / 8);
  for (let i = -8; i < 8; i++) {
    for (let j = -8; j < 8; j++) {
      c.beginPath();
      c.moveTo(warp(i), j * step * z(i));
      c.lineTo(warp(i + 1), j * step * z(i + 1));
      c.lineTo(warp(i + 1), (j + 1) * step * z(i + 1));
      c.lineTo(warp(i), (j + 1) * step * z(i));
      c.closePath();
      c.fillStyle =
        "rgba(0,0,7," + (0.17 + 0.15 * Math.sin(i * 53 + j * 19)) + ")";
      c.fill();
    }
  }
  for (let k = -32; k <= 32; k++) {
    let t = k / 4;
    c.strokeStyle = k % 4 ? "#b7caff12" : "#010414b0";
    c.lineWidth = k % 4 ? 0.7 : 1.6;
    c.beginPath();
    c.moveTo(warp(t), -h);
    c.lineTo(warp(t), h);
    for (let i = -32; i <= 32; i++)
      c[i === -32 ? "moveTo" : "lineTo"](warp(i / 4), t * step * z(i / 4));
    c.stroke();
    if (k % 4 === 0)
      for (let j = -8; j <= 8; j++) {
        const u = warp(t),
          v = j * step * z(t),
          a = step * 0.05;
        c.fillStyle = "#a8c1ff50";
        c.fillRect(u - a, v - 1, 2 * a, 2);
        c.fillRect(u - 1, v - a, 2, 2 * a);
      }
  }
  if (orion) {
    // Orion's belt sits between the shoulder and foot stars.
    for (let i = 1; i < 950; i++) {
      const a = Math.sin(i * 23.73) * 9317,
        b = Math.cos(i * 8.17) * 219;
      c.fillStyle =
        "rgba(195,215,255," + (0.2 + 0.46 * Math.abs(Math.sin(i))) + ")";
      c.fillRect(
        (a - Math.round(a)) * w,
        (b - Math.round(b)) * h,
        1 + (i % 3) * 0.55,
        1 + (i % 3) * 0.55,
      );
    }
    const stars = [
      [-65, -85],
      [38, -69],
      [18, -5],
      [0, 0],
      [-19, 5],
      [-44, 69],
      [65, 83],
    ];
    c.save();
    c.translate(-w * 0.29, -h * 0.24);
    c.rotate(-0.44);
    c.scale(w / 1450, w / 1450);
    c.strokeStyle = "#adc6fc65";
    c.beginPath();
    for (const j of [0, 1, 2, 3, 4, 0, 4, 5, 6, 2]) c.lineTo(...stars[j]);
    c.stroke();
    for (const [a, b] of stars) {
      c.fillStyle = "#ffffff";
      c.shadowColor = "#99caff";
      c.shadowBlur = 12;
      c.beginPath();
      c.arc(a, b, 3, 0, 7);
      c.fill();
      c.fillRect(a - 10, b - 0.6, 20, 1.2);
      c.fillRect(a - 0.6, b - 10, 1.2, 20);
    }
    c.restore();
  }
  const r = Math.min(h * 0.374, w * 0.4);
  c.strokeStyle = orion ? "#a6a2ff66" : "#43efff44";
  c.lineWidth = 1;
  c.beginPath();
  c.arc(0, 0, r, 0, 7);
  c.stroke();
  for (let i = 0; i < 180; i++) {
    c.rotate(Math.PI / 90);
    c.fillStyle = i % 5 ? "#aecfff52" : "#aeffff8c";
    c.fillRect(0, r + 5, 1.3, i % 5 ? 4 : 12);
  }
  c.fillStyle = "#fff";
  c.font = "800 240px Manrope";
  c.letterSpacing = "-11px";
  const m = c.measureText(title.textContent);
  c.scale(
    (w * 0.91) / (m.actualBoundingBoxRight + m.actualBoundingBoxLeft),
    Math.min(h * 0.226, w * (orion ? 0.24 : 0.175)) /
      (m.actualBoundingBoxAscent + m.actualBoundingBoxDescent),
  );
  c.fillText(
    title.textContent,
    (m.actualBoundingBoxLeft - m.actualBoundingBoxRight) / 2,
    (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2,
  );
  const tex = new T.CanvasTexture(image);
  tex.colorSpace = T.SRGBColorSpace;
  return tex;
}
const shader = `
uniform sampler2D screen;
uniform vec2 size;
uniform float glass;
uniform vec3 tint;
varying vec3 N,V;
void main(){
 vec3 n=normalize(N),v=normalize(V);
 vec3 r=reflect(-v,n);
 float edge=pow(1.-abs(dot(n,v)),2.);
 vec2 p=gl_FragCoord.xy/size;
 vec2 offset=refract(-v,n,.64).xy*vec2(size.y/size.x,1.)*.27;
 vec2 split=offset*(.035+.11*edge);
 vec3 bg=vec3(texture2D(screen,p+offset+split).r,texture2D(screen,p+offset).g,texture2D(screen,p+offset-split).b);
 float band=abs(r.y+.33*r.x+.15*sin(r.z*7.));
 float light=exp(-band*band*48.)+.78*exp(-abs(r.x+.58)*22.)+.48*exp(-abs(r.y-.7)*38.);
 float hair=pow(abs(sin(r.x*8.+r.y*3.)),65.);
 vec3 color=tint*(.27+.64*abs(r.x))+.13*vec3(.5,.6,1.)*sin(12.*r.z);
 color+=mix(tint,vec3(.92,.98,1.),.77)*light+hair*vec3(.18,.29,.46);
 color+=edge*vec3(.67,.85,1.1);
 color=mix(color*.76,color*.65+bg*vec3(.85,.95,1.1),glass);
 gl_FragColor=vec4(color,1.);
}`;
function createWorld() {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(36, 1, 0.1, 50),
    object = new T.Group();
  const uniforms = {
    screen: { value: null },
    size: { value: new T.Vector2() },
    glass: { value: 0.8 },
    tint: {
      value: orion
        ? new T.Vector3(0.41, 0.18, 1)
        : new T.Vector3(0.01, 0.46, 1),
    },
  };
  const material = new T.ShaderMaterial({
    uniforms,
    vertexShader: `varying vec3 N,V;void main(){vec4 pos=modelViewMatrix*vec4(position,1.);N=normalMatrix*normal;V=-pos.xyz;gl_Position=projectionMatrix*pos;}`,
    fragmentShader: shader,
  });
  for (let i = -1; i <= 1; i++) {
    const ring = new T.Mesh(
      new T.TorusGeometry(1.33, 0.165, 48, 192),
      material,
    );
    ring.rotation.set(0.31 + i * 0.54, i * 0.96, 0.48, "ZXY");
    object.add(ring);
  }
  const lens = new T.Mesh(new T.SphereGeometry(0.42, 64, 32), material);
  object.add(lens);
  const iris = new T.Mesh(
    new T.TorusGeometry(0.28, 0.024, 16, 90),
    new T.MeshBasicMaterial({ color: 0x96faff }),
  );
  iris.position.z = 0.32;
  object.add(iris);
  scene.add(object);
  const axes = $("#reset canvas").getContext("2d");
  function resize() {
    const ratio = Math.min(devicePixelRatio, 1.55, 1800 / canvas.clientWidth);
    renderer.setSize(
      Math.round(canvas.clientWidth * ratio),
      Math.round(canvas.clientHeight * ratio),
      false,
    );
    camera.aspect = canvas.width / canvas.height;
    camera.updateProjectionMatrix();
    uniforms.size.value.set(canvas.width, canvas.height);
    scene.background?.dispose();
    scene.background = uniforms.screen.value = backdrop(
      canvas.width,
      canvas.height,
    );
  }
  resize();
  new ResizeObserver(resize).observe(canvas);
  title.style.clipPath = "inset(100%)";
  return (progress) => {
    const t = reduced.matches ? 0 : progress;
    camera.position.z =
      ((orion ? 6.95 : 7.12) * Math.max(1, 1.02 / camera.aspect)) /
      (1 + t * 0.42);
    object.rotation.set(
      (orion ? 0.22 : 0.08) + x + py * 0.45 + t * 0.65,
      -0.26 + y + px * 0.58 + t * 1.45,
      (orion ? 0.12 : 0) + t * 0.62,
    );
    uniforms.glass.value = slider.value / 100;
    renderer.render(scene, camera);
    axes.clearRect(0, 0, 164, 164);
    axes.strokeStyle = "#ffffff77";
    for (const [i, label] of ["X", "Y", "Z"].entries()) {
      const a = new T.Vector3()
        .setComponent(i, 1)
        .applyQuaternion(object.quaternion);
      const u = 82 + a.x * 57,
        v = 82 - a.y * 57;
      axes.beginPath();
      axes.moveTo(82 - a.x * 57, 82 + a.y * 57);
      axes.lineTo(u, v);
      axes.stroke();
      axes.fillStyle = ["#ff807e", "#75f7be", "#90afff"][i];
      axes.beginPath();
      axes.arc(u, v, 11, 0, 7);
      axes.fill();
      axes.fillStyle = "#050819";
      axes.font = "bold 13px monospace";
      axes.fillText(label, u - 4, v + 4);
    }
  };
}
let draw = () => {};
function update() {
  const p = clamp(scrollY / Math.max(1, $(".pin").offsetHeight), 0, 3);
  const enter = clamp((p - 0.36) / 0.58),
    step = clamp(p - 1, 0, 2);
  front.style.opacity = 1 - clamp(p * 2);
  front.style.visibility = p > 0.52 ? "hidden" : "visible";
  deck.style.visibility = enter ? "visible" : "hidden";
  deck.style.opacity = enter;
  canvas.style.opacity = 1 - enter * 0.69;
  title.style.opacity = 1 - enter;
  document.querySelectorAll("article").forEach((el, i) => {
    const d = i - step;
    el.inert = Math.round(step) !== i;
    el.style.transform =
      "translateX(" +
      d * 112 +
      "%) rotateY(" +
      -d * 36 +
      "deg) translateZ(" +
      (-Math.abs(d) * 170 - (1 - enter) * 600) +
      "px)";
    el.style.opacity = 1 - clamp(Math.abs(d) * 0.52);
  });
  document
    .querySelectorAll(".steps a")
    .forEach((el, i) =>
      el.setAttribute("aria-current", Math.round(step) === i),
    );
  if (scrollY < 3.99 * innerHeight) draw(p);
}
function schedule() {
  if (scrollY > 4.15 * innerHeight) return;
  if (!pending) {
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      update();
    });
  }
}
let pending = false;
addEventListener("scroll", schedule, { passive: true });
for (const type of ["pointermove", "pointerleave", "keydown", "input", "click"])
  $(".pin").addEventListener(type, schedule, true);
addEventListener("keydown", (e) => {
  if (
    e.altKey ||
    e.metaKey ||
    e.ctrlKey ||
    e.target.closest("input,button,canvas") ||
    scrollY > 3.12 * $(".pin").offsetHeight
  )
    return;
  if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
  const i =
    Math.round(scrollY / $(".pin").offsetHeight) +
    (e.key === "ArrowRight" ? 1 : -1);
  const id = ["top", "story", "score-step", "action", "workspace"][i];
  if (id) {
    e.preventDefault();
    location.hash = id;
  }
});
document.fonts.ready.then(() => {
  try {
    draw = createWorld();
  } catch (err) {
    console.warn("Static overview", err);
    reset.hidden = true;
    slider.parentElement.hidden = true;
    canvas.hidden = true;
    canvas.tabIndex = -1;
  }
  schedule();
});
new ResizeObserver(schedule).observe($(".pin"));
