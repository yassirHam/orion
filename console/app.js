const select = (q) => document.querySelector(q);
const cards = [...document.querySelectorAll("article")];
const statusLine = select("#status");
function metrics(values) {
  document
    .querySelectorAll(".metrics strong")
    .forEach((node, i) => (node.textContent = values[i]));
}
function chapter(i, headline, graphic, caption) {
  const c = cards[i];
  c.querySelector("h3").textContent = headline;
  c.querySelector(".plot").innerHTML =
    '<svg viewBox="0 0 480 180" aria-hidden="true" fill="none" stroke="#98cdff" stroke-width="3">' +
    graphic +
    "</svg>";
  if (caption) c.querySelector("p").textContent = caption;
}
function verdict(ok) {
  return (
    '<circle cx="240" cy="90" r="68"/><path stroke-width="7" d="' +
    (ok ? "M204 90l24 24 48-52" : "M210 60l60 60M270 60l-60 60") +
    '"/>'
  );
}
const pct = (n) => (n * 100).toFixed(1) + "%";
async function classify(file) {
  const r = await fetch("/inspect", {
    method: "POST",
    headers: { "X-Orion": "inspect" },
    body: file,
  });
  if (!r.ok)
    throw Error("Choose a PNG, JPEG or WebP up to 8 MB and 16 megapixels.");
  return r.json();
}
async function sample(name) {
  return (await fetch(name + ".png")).blob();
}
async function setup() {
  const {
    name,
    dataset,
    metrics: m,
    seed,
  } = await (await fetch("/model")).json();
  statusLine.textContent = dataset + " · Held-out evaluation";
  select("#model").textContent = name + " · Seed " + seed;
  metrics([
    pct(m.accuracy),
    pct(m.per_class.defective.f1),
    pct(m.per_class.defective.recall),
    m.confusion_matrix.flat().reduce((a, b) => a + b),
  ]);
  select("#threshold").textContent = "Decision threshold " + pct(m.threshold);
  select(".track i").style.left = pct(m.threshold);
  cards[0].querySelector(".plot").innerHTML =
    '<img src="scratch.png" alt="Synthetic widget with a scratch">';
  const r = await classify(await sample("scratch"));
  chapter(
    1,
    pct(r.score),
    '<path stroke="#364669" stroke-width="16" d="M40 90h400"/><path stroke-width="16" d="M40 90h' +
      400 * r.score +
      '"/><path stroke="white" d="M' +
      (40 + 400 * m.threshold) +
      ' 50v80"/>',
    "The bar shows the scratch sample’s defect score. The white line marks the " +
      pct(m.threshold) +
      " threshold.",
  );
  chapter(
    2,
    r.defective ? "Flag for review" : "Missed scratch",
    verdict(r.defective),
    r.defective
      ? "The score reaches the threshold. An inspector would review this part."
      : "The score falls below the threshold, so the model misses this known defect.",
  );
}
setup().catch(() => {
  statusLine.textContent = "Model unavailable";
  cards
    .slice(1)
    .forEach((_, i) =>
      chapter(i + 1, "Unavailable", "", "Start the local model server."),
    );
});
let url,
  requestId = 0;
async function inspect(source) {
  const id = ++requestId,
    preview = select("#drop img");
  select("#decision").textContent = "Inspecting…";
  select("#message").textContent = "";
  select("#score").style.width = "0";
  preview.hidden = true;
  try {
    const file = await source;
    if (id !== requestId) return;
    if (file.size > 8388608) throw Error("Maximum image size is 8 MB.");
    const r = await classify(file);
    if (id !== requestId) return;
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(file);
    preview.src = url;
    preview.hidden = false;
    select("#decision").textContent = r.defective
      ? "Defect detected"
      : "No defect detected";
    select("#message").textContent = "Defect score " + pct(r.score);
    select("#score").style.width = pct(r.score);
  } catch (e) {
    if (id === requestId) {
      select("#decision").textContent = "Inspection failed";
      select("#message").textContent = e.message;
    }
  }
}
select("#drop input").onchange = (e) => {
  if (e.target.files.length) inspect(e.target.files[0]);
  e.target.value = "";
};
for (const name of ["good", "scratch"])
  select("#" + name).onclick = () => inspect(sample(name));
for (const [name, value] of Object.entries({
  TCN: 14.3,
  LSTM: 14.4,
  Transformer: 16.4,
  Ridge: 16.8,
})) {
  select("#bars").insertAdjacentHTML(
    "beforeend",
    '<div class="bench"><span>' +
      name +
      '</span><div class="bar" style="width:' +
      (value / 16.8) * 100 +
      '%"></div><small>' +
      value +
      "</small></div>",
  );
}
