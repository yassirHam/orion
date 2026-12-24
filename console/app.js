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
    '<svg viewBox="0 0 480 180" aria-hidden="true" fill="none" stroke="#ca400a" stroke-width="3">' +
    graphic +
    "</svg>";
  if (!graphic) c.querySelector(".plot").replaceChildren();
  c.querySelector("p").textContent = caption || "";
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
    signal: AbortSignal.timeout(15000),
    method: "POST",
    headers: { "X-Orion": "inspect" },
    body: file,
  });
  if (r.status === 404 || r.status >= 500)
    throw Error(
      "Start Orion with python -m scripts.console to inspect images.",
    );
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
  } = await (
    await fetch("/model", { signal: AbortSignal.timeout(10000) })
  ).json();
  statusLine.textContent = dataset === "synthetic_widget" ? "Synthetic test set" : dataset;
  select("#model").textContent = name.replaceAll("_", " ").toUpperCase();
  metrics([
    pct(m.accuracy),
    pct(m.per_class.defective.f1),
    pct(m.per_class.defective.recall),
    m.confusion_matrix.flat().reduce((a, b) => a + b),
  ]);
  select("#threshold").textContent = "Decision threshold " + pct(m.threshold);
  select(".track i").style.left = pct(m.threshold);
  document.body.dataset.threshold = m.threshold;
  return m.threshold;
}

const modelReady = setup().catch(() => {
  statusLine.textContent = "Model unavailable";
  select("#model").textContent = "Model unavailable";
  return null;
});
let chosen;
async function compare(name) {
  chosen = name;
  const scratched = name === "scratch";
  for (const button of document.querySelectorAll("[data-sample]"))
    button.setAttribute("aria-pressed", button.dataset.sample === name);
  const photo = cards[0].querySelector("img");
  photo.src = name + ".png";
  photo.alt = scratched
    ? "Synthetic part with a scratch"
    : "Clean synthetic part";
  cards[0].querySelector("h3").textContent = scratched ? "Scratched" : "Clean";
  document.body.dataset.sample = name;
  delete document.body.dataset.score;
  chapter(1, "Scoring…", "");
  chapter(2, "Checking…", "");
  document.dispatchEvent(new Event("classified"));
  try {
    const threshold = await modelReady;
    if (threshold === null) throw Error();
    const r = await classify(await sample(name));
    if (chosen !== name) return;
    document.body.dataset.score = r.score;
    chapter(
      1,
      pct(r.score),
      '<path stroke="#dad9d6" stroke-width="16" d="M10 90h460"/><path stroke-width="16" d="M10 90h' +
        460 * r.score +
        '"/><path stroke="black" d="M' +
        (10 + 460 * threshold) +
        ' 57v66"/>',
      "Review threshold " + pct(threshold),
    );
    const outcome = scratched
      ? (r.defective ? "Review" : "Missed scratch")
      : (r.defective ? "False alarm" : "Passed");
    chapter(2, outcome, verdict(scratched === r.defective));
  } catch {
    if (chosen !== name) return;
    chapter(
      1,
      "No score yet",
      "",
      "Start the model server and reload.",
    );
    chapter(
      2,
      "No decision",
      "",

    );
  }
  document.dispatchEvent(new Event("classified"));
}
for (const button of document.querySelectorAll("[data-sample]"))
  button.onclick = () => compare(button.dataset.sample);
compare("scratch");
let url,
  requestId = 0;
async function inspect(source, name) {
  for (const button of document.querySelectorAll(".actions button"))
    button.setAttribute("aria-pressed", button.id === name);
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

    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type))
      throw Error("Choose a PNG, JPEG or WebP image.");
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(file);
    preview.src = url;
    preview.hidden = false;
    const r = await classify(file);
    if (id !== requestId) return;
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
select(".next").addEventListener("click", (event) => {
  if (event.currentTarget.hash === "#workspace")
    inspect(sample(chosen), chosen);
});
select("#drop img").onerror = (e) => {
  e.target.hidden = true;
};
select("#drop input").onchange = (e) => {
  if (e.target.files.length) inspect(e.target.files[0]);
  e.target.value = "";
};
for (const name of ["good", "scratch"])
  select("#" + name).onclick = () => inspect(sample(name), name);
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

const bars = select("#bars");
bars.classList.add("waiting");
new IntersectionObserver(([entry], observer) => {
  if (!entry.isIntersecting) return;
  bars.classList.remove("waiting");
  observer.disconnect();
}).observe(bars);


/* ===== ORION Research Laboratory — Genuine PatchCore & Recorded Study Data ===== */
(function initOrionResearchLab() {
  const R = window.ORION_RESEARCH;
  if (!R) return;

  let activeCatId = R.mvtec[0].id;
  let activeRule = "q99_val";
  let viewMode = "overlay";
  let opacity = 0.75;
  let threshold = 0.25;
  let pcPayload = null;
  let activeSampleIdx = 1; // default to scratch if available
  let rulJson = null;
  const imgCache = new Map();

  const sampleNames = {good: "Clean", scratch: "Scratch", spot: "Spot"};
  const getCat = () => R.mvtec.find((c) => c.id === activeCatId) || R.mvtec[0];

  /* Scientific colormap (dark blue -> cyan -> yellow -> orange -> red) */
  function jetColor(v) {
    const t = Math.max(0, Math.min(1, v));
    const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 3))));
    const g = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 2))));
    const b = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 1))));
    return [r, g, b];
  }

  function renderGenuinePatchCore() {
    const canvas = select("#patchcore-canvas");
    if (!canvas || !pcPayload || !pcPayload.samples.length) return;
    const sample = pcPayload.samples[activeSampleIdx] || pcPayload.samples[0];
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#161513";
    ctx.fillRect(0, 0, w, h);

    // Square centered display area for crisp 1:1 widget inspection
    const side = Math.min(w, h) - 24;
    const ox = Math.floor((w - side) / 2);
    const oy = Math.floor((h - side) / 2);

    const drawWithImage = (img) => {
      ctx.fillStyle = "#161513";
      ctx.fillRect(0, 0, w, h);

      if (viewMode !== "heatmap" && img) {
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, ox, oy, side, side);
        ctx.imageSmoothingEnabled = true;
      }

      // Build genuine PatchCore grid offscreen canvas and bilinearly upsample
      const gh = sample.grid_h;
      const gw = sample.grid_w;
      const off = document.createElement("canvas");
      off.width = gw;
      off.height = gh;
      const octx = off.getContext("2d");
      const imgData = octx.createImageData(gw, gh);

      let minX = gw, minY = gh, maxX = -1, maxY = -1, hitCount = 0;
      for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
          const val = sample.norm_map[y][x];
          if (val >= threshold) {
            hitCount++;
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
          }
          const idx = (y * gw + x) * 4;
          const [r, g, b] = jetColor(val);
          const a = viewMode === "heatmap"
            ? 255
            : Math.round(255 * opacity * Math.max(0.12, val));
          imgData.data[idx] = r;
          imgData.data[idx + 1] = g;
          imgData.data[idx + 2] = b;
          imgData.data[idx + 3] = a;
        }
      }
      octx.putImageData(imgData, 0, 0);

      if (viewMode !== "regions") {
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, ox, oy, side, side);
        ctx.restore();
      }

      // Draw genuine thresholded bounding box over anomalous patches
      if (hitCount > 0) {
        const bx = ox + (minX / gw) * side;
        const by = oy + (minY / gh) * side;
        const bw = ((maxX - minX + 1) / gw) * side;
        const bh = ((maxY - minY + 1) / gh) * side;
        ctx.save();
        ctx.strokeStyle = "#6ff7d4";
        ctx.lineWidth = 2;
        ctx.setLineDash(viewMode === "regions" ? [] : [6, 4]);
        ctx.strokeRect(bx, by, bw, bh);
        ctx.setLineDash([]);
        ctx.restore();
      }

      const info = select("#map-info");
      if (info) {
        info.textContent = `WRN-50-2 · ${pcPayload.bank_size} reference patches · ${gw}×${gh} grid · ${sample.inference_ms} ms · ${hitCount} patches selected · Peak ${sample.norm_peak.toFixed(2)}`;
      }
      const threshRaw = sample.threshold_max_cal ?? sample.threshold_q99;
      ctx.fillText(`Calib max (${pcPayload.n_cal_images || 10} held-out): ${threshRaw}`, 10, 100);

      const meta = select("#stage-meta");
      if (meta) {
        meta.textContent = `${sample.predicted_defective ? "Flagged" : "Passed"} · Score ${sample.image_score} · Threshold ${threshRaw}`;
      }
      renderExplainVerdict();
    };

    if (imgCache.has(sample.image)) {
      drawWithImage(imgCache.get(sample.image));
    } else {
      const im = new Image();
      im.onload = () => {
        imgCache.set(sample.image, im);
        drawWithImage(im);
      };
      im.onerror = () => drawWithImage(null);
      im.src = sample.image;
    }
  }

  function renderExplainVerdict() {
    const verdictEl = select("#vqa-verdict");
    const noteEl = select("#vqa-sample-note");
    if (!verdictEl) return;
    const sample = pcPayload && pcPayload.samples ? pcPayload.samples[activeSampleIdx] : null;
    if (sample) {
      const threshRaw = sample.threshold_max_cal ?? sample.threshold_q99;
      const decision = sample.predicted_defective ? "Review" : "Passed";
      verdictEl.textContent = decision;
      if (noteEl) {
        noteEl.textContent = `${sampleNames[sample.id] || sample.label} · Score ${sample.image_score} · Threshold ${threshRaw}`;
      }
    } else {
      verdictEl.textContent = "Awaiting PatchCore sample";
    }
  }

  function renderCategoryViews() {
    const cat = getCat();
    const catBox = select("#mvtec-cats");
    if (catBox) {
      catBox.querySelectorAll("button").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.cat === cat.id));
      });
    }

    const cal = cat.calibration[activeRule];
    const calEl = select("#calib-readout");
    if (calEl && cal) {
      const sign = cat.shiftSD >= 0 ? "+" : "";
      calEl.textContent = `MVTec ${cat.label} shift: ${sign}${cat.shiftSD.toFixed(2)} val SD · Recall ${cal.recall.toFixed(1)}% · FPR ${cal.fpr.toFixed(1)}%`;
    }

    const fillStats = (id, d) => {
      const el = select(id);
      if (!el) return;
      el.innerHTML = [
        ["Img AUROC", d.img.toFixed(1) + "%"],
        ["Pix AUROC", d.pix.toFixed(1) + "%"],
        ["AUPRO@30%", d.aupro.toFixed(1) + "%"],
        ["kNN ms/img", d.ms + " ms"],
      ]
        .map(([k, v]) => `<div class="stat-cell"><small>${k}</small><b>${v}</b></div>`)
        .join("");
    };
    fillStats("#cmp-cnn-stats", cat.cnn);
    fillStats("#cmp-vit-stats", cat.vit);

    document.querySelectorAll("#cmp-table tbody tr").forEach((tr) => {
      tr.classList.toggle("selected", tr.dataset.cat === cat.id);
    });

    const badge = select("#vqa-cat-badge");
    if (badge) badge.textContent = `MVTec AD · ${cat.label}`;
    const recLabel = select("#vqa-recorded-label");
    if (recLabel) {
      recLabel.textContent = `SmolVLM · ${cat.defectType}`;
    }
    renderExplainVerdict();
    const vqaMetrics = select("#vqa-metrics");
    if (vqaMetrics) {
      vqaMetrics.textContent = `SmolVLM-256M yes/no AUROC: ${cat.vqa.vlmAuroc.toFixed(3)} · acc@0.5: ${(cat.vqa.vlmAcc * 100).toFixed(0)}% · mean P(defect) good/defective: ${cat.vqa.pGood.toFixed(2)} / ${cat.vqa.pDef.toFixed(2)}`;
    }
    const quoteEl = select("#vqa-quote");
    if (quoteEl) quoteEl.textContent = `“${cat.vqa.report}”`;
    const warnEl = select("#vqa-warning");
    if (warnEl) {
      warnEl.hidden = !cat.vqa.hallucination;
      warnEl.textContent = cat.vqa.hallucinationNote || "";
    }

    const clipEl = select("#clip-bars");
    if (clipEl) {
      select("#clip-category").textContent = cat.label + " · AUPRO";
      const items = [
        ["Language 0-shot", cat.clip.zero, false],
        ["Vision 1-shot", cat.clip.v1, false],
        ["Naive fusion 1-shot", cat.clip.naive1, false],
        ["Calibrated fusion 1-shot", cat.clip.cal1, true],
        ["Calibrated fusion 4-shot", cat.clip.cal4, true],
      ];
      clipEl.innerHTML = items
        .map(
          ([name, val, accent]) =>
            `<div class="mrow"><span>${name}</span><div class="mtrack"><div class="mfill ${accent ? "accent" : ""}" style="width:${val}%"></div></div><span>${val.toFixed(1)}%</span></div>`,
        )
        .join("");
    }
  }

  // Load genuine PatchCore evidence JSON
  fetch("evidence/patchcore_outputs.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data) return;
      pcPayload = data;
      const scratchIdx = data.samples.findIndex((s) => s.id === "scratch");
      activeSampleIdx = scratchIdx >= 0 ? scratchIdx : 0;
      threshold = Math.max(0.1, Math.min(0.85, data.threshold_max_cal_norm ?? data.threshold_q99_norm ?? 0.25));
      const thIn = select("#heatmap-thresh");
      if (thIn) {
        thIn.value = String(Math.round(threshold * 100));
        select("#thresh-val").textContent = threshold.toFixed(2);
      }
      const pill = select("#pc-evidence-pill");
      if (pill) pill.textContent = `Recorded`;
      const sBox = select("#pc-samples");
      if (sBox) {
        sBox.innerHTML = data.samples
          .map(
            (s, i) =>
              `<button type="button" data-idx="${i}" aria-pressed="${i === activeSampleIdx}">${sampleNames[s.id] || s.label}</button>`,
          )
          .join("");
        sBox.onclick = (e) => {
          const btn = e.target.closest("button[data-idx]");
          if (!btn) return;
          activeSampleIdx = Number(btn.dataset.idx);
          sBox.querySelectorAll("button").forEach((b) =>
            b.setAttribute("aria-pressed", String(b === btn)),
          );
          renderGenuinePatchCore();
        };
      }
      renderGenuinePatchCore();
    })
    .catch(() => {
      const meta = select("#stage-meta");
      if (meta) meta.textContent = "No saved heatmaps. Run python -m scripts.export_console_evidence.";
    });

  // Category buttons (MVTec recorded results)
  const catBox = select("#mvtec-cats");
  if (catBox) {
    catBox.innerHTML = R.mvtec
      .map((c, i) => `<button type="button" data-cat="${c.id}" aria-pressed="${i === 0}">${c.label}</button>`)
      .join("");
    catBox.onclick = (e) => {
      const btn = e.target.closest("button[data-cat]");
      if (!btn) return;
      activeCatId = btn.dataset.cat;
      renderCategoryViews();
    };
  }

  const opInput = select("#heatmap-opacity");
  if (opInput) {
    opInput.oninput = () => {
      opacity = Number(opInput.value) / 100;
      select("#opacity-val").textContent = opInput.value + "%";
      renderGenuinePatchCore();
    };
  }
  const thInput = select("#heatmap-thresh");
  if (thInput) {
    thInput.oninput = () => {
      threshold = Number(thInput.value) / 100;
      select("#thresh-val").textContent = threshold.toFixed(2);
      renderGenuinePatchCore();
    };
  }
  const vmBox = select("#view-modes");
  if (vmBox) {
    vmBox.onclick = (e) => {
      const btn = e.target.closest("button[data-mode]");
      if (!btn) return;
      viewMode = btn.dataset.mode;
      vmBox.querySelectorAll("button").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn)),
      );
      renderGenuinePatchCore();
    };
  }
  const ruleBox = select("#calib-rules");
  if (ruleBox) {
    ruleBox.onclick = (e) => {
      const btn = e.target.closest("button[data-rule]");
      if (!btn) return;
      activeRule = btn.dataset.rule;
      ruleBox.querySelectorAll("button").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn)),
      );
      renderCategoryViews();
    };
  }

  const failEl = select("#failure-cards");
  if (failEl) {
    failEl.innerHTML = R.failureCases
      .map((f) => `<div class="failure-card"><h4>${f.title}</h4><span class="tag">${f.tag}</span><p>${f.detail}</p></div>`)
      .join("");
  }

  const tbody = select("#cmp-table tbody");
  if (tbody) {
    tbody.innerHTML = R.mvtec
      .map((c) => {
        const sign = c.delta.aupro >= 0 ? "+" : "";
        const cls = c.delta.aupro >= 0 ? "delta-pos" : "delta-neg";
        return `<tr data-cat="${c.id}"><td><b>${c.label}</b></td><td>${c.cnn.img.toFixed(1)}%</td><td>${c.vit.img.toFixed(1)}%</td><td>${c.cnn.aupro.toFixed(1)}%</td><td>${c.vit.aupro.toFixed(1)}%</td><td class="${cls}">${sign}${c.delta.aupro.toFixed(2)} pp</td><td>${c.cnn.ms} / ${c.vit.ms} ms</td></tr>`;
      })
      .join("");
    tbody.onclick = (e) => {
      const tr = e.target.closest("tr[data-cat]");
      if (!tr) return;
      activeCatId = tr.dataset.cat;
      renderCategoryViews();
    };
  }

  const fGrid = select("#fusion-grid");
  if (fGrid) {
    fGrid.innerHTML = R.fusion3d
      .map(
        (g) => `<div class="fusion-card ${g.significant ? "sig" : ""}">
          <h4>${g.gear}</h4>
          <div class="fline"><span>RGB AUROC</span><b>${g.rgb.toFixed(1)}%</b></div>
          <div class="fline"><span>Depth AUROC</span><b>${g.depth.toFixed(1)}%</b></div>
          <div class="fline"><span>Late Mean</span><b>${g.lateMean.toFixed(1)}%</b></div>
          <div class="fline"><span>Δ vs RGB (95% CI)</span><b>${g.diffMean}</b></div>
          <p>${g.note}</p>
        </div>`,
      )
      .join("");
  }

  // ===== Recorded RUL Results (docs/results_rul.json) =====
  let activeSubset = "FD001";
  function renderRecordedRul() {
    const sub = R.rulSubsets[activeSubset];
    select("#rul-meta").textContent =
      `${sub.name} · ${sub.regimes} · ${sub.features} sensor features · ${sub.engines}`;
    const rec = rulJson ? rulJson[activeSubset] : null;
    const fmt = (k, dec = 2) =>
      rec && rec[k] ? `${rec[k].mean.toFixed(dec)} ± ${rec[k].std.toFixed(dec)}` : "—";
    const tel = select("#rul-telemetry");
    if (tel) {
      tel.innerHTML = `
        <div class="tel-card alert">
          <small>TCN · RMSE</small>
          <b>${rec ? fmt("tcn.test_rmse", 2) : sub.rmse.tcn} cycles</b>
        </div>
        <div class="tel-card">
          <small>LSTM · RMSE</small>
          <b>${rec ? fmt("lstm.test_rmse", 2) : sub.rmse.lstm} cycles</b>
        </div>
        <div class="tel-card">
          <small>Transformer / Ridge RMSE</small>
          <b>${rec ? rec["transformer.test_rmse"].mean.toFixed(1) : sub.rmse.transformer} / ${rec ? rec["ridge.test_rmse"].mean.toFixed(1) : sub.rmse.ridge}</b>

        </div>`;
    }
  }

  fetch("evidence/results_rul.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      rulJson = d;
      renderRecordedRul();
    })
    .catch(() => renderRecordedRul());

  const subBox = select("#rul-subsets");
  if (subBox) {
    subBox.innerHTML = Object.keys(R.rulSubsets)
      .map((k, i) => `<button type="button" data-sub="${k}" aria-pressed="${i === 0}">${k}</button>`)
      .join("");
    subBox.onclick = (e) => {
      const btn = e.target.closest("button[data-sub]");
      if (!btn) return;
      activeSubset = btn.dataset.sub;
      subBox.querySelectorAll("button").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn)),
      );
      renderRecordedRul();
    };
  }

  // Export Research Report (JSON)
  const expBtn = select("#orion-export-btn");
  if (expBtn) {
    expBtn.onclick = () => {
      const bundle = {
        exported_at: new Date().toISOString(),
        project: "ORION",
        provenance: R.provenance,
        patchcore_live_evidence: pcPayload,
        mvtec_results: R.mvtec,
        fusion_3d_adam: R.fusion3d,
        rul_results: rulJson || R.rulSubsets,
      };
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `orion-research-report-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(a.href);
    };
  }

  // Maintenance Planner (Live POST /plan)
  const PLAN_PRESETS = [
    { label: "Nominal", query: "T30 routine check", vis: 0.12, rul: 118, ent: 0.18 },
    { label: "Early wear", query: "T50 exhaust temperature drift", vis: 0.42, rul: 68, ent: 0.35 },
    { label: "High uncertainty", query: "vib_rms bearing anomaly", vis: 0.48, rul: 74, ent: 1.48 },
    { label: "Surface + RUL", query: "T30 HPC blade scratch", vis: 0.78, rul: 41, ent: 0.31 },
    { label: "Critical RUL floor", query: "Ps30 pressure drop", vis: 0.25, rul: 12, ent: 0.22 },
    { label: "Severe multimodal", query: "T30 HPC Outlet Temperature rise", vis: 0.94, rul: 18, ent: 0.28 },
    { label: "Missing telemetry", query: "unrecognized_asset_xyz", vis: "", rul: "", ent: "" },
  ];

  async function runPlanner() {
    const qEl = select("#plan-query");
    const vEl = select("#plan-vis");
    const rEl = select("#plan-rul");
    const eEl = select("#plan-ent");
    const pill = select("#plan-urgency-pill");
    const stats = select("#plan-stats");
    const rat = select("#plan-rationale");
    const evEl = select("#plan-evidence");
    const trEl = select("#plan-trace");
    if (!qEl || !stats) return;

    const payload = { query: qEl.value.trim() };
    if (vEl && vEl.value !== "") payload.vision_score = Number(vEl.value);
    if (rEl && rEl.value !== "") payload.rul_cycles = Number(rEl.value);
    if (eEl && eEl.value !== "") payload.uncertainty_entropy = Number(eEl.value);

    if (pill) pill.textContent = "Running…";
    try {
      const res = await fetch("/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Orion": "plan" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      if (pill) pill.textContent = `${d.urgency_level} · ${d.total_latency_ms} ms`;
      stats.innerHTML = [
        ["Priority", Number(d.priority_score).toFixed(2)],
        ["Urgency", d.urgency_level],
        ["Action", d.recommended_action.replace(/_/g, " ")],
        ["Human escalation", d.escalated_to_human ? "YES" : "No"],
      ]
        .map(([k, v]) => `<div class="stat-cell"><small>${k}</small><b>${v}</b></div>`)
        .join("");
      if (rat) rat.textContent = (d.fusion_decision && d.fusion_decision.rationale) || "";
      if (evEl) {
        const risks = (d.fusion_decision && d.fusion_decision.component_risks) || {};
        const weights = (d.fusion_decision && d.fusion_decision.weights_used) || {};
        const modLines = Object.keys(risks).length
          ? Object.keys(risks).map((k) => `${k}: risk ${risks[k]} (w=${weights[k]})`).join(" · ")
          : "No active telemetry modalities";
        const sops = (d.procedures && d.procedures.length) ? d.procedures.join(", ") : "None found";
        evEl.innerHTML = `<p class="subcopy"><b>Modalities:</b> ${modLines}</p><p class="subcopy"><b>Procedures:</b> ${sops}</p>`;
      }
      if (trEl) {
        trEl.innerHTML = (d.trace || [])
          .map((s) => `<p class="subcopy">${s.step_index}. <code>${s.node}</code> → <code>${s.tool}</code> (${s.latency_ms} ms)</p>`)
          .join("");
      }
    } catch (err) {
      if (pill) pill.textContent = "Offline / Error";
      if (rat) rat.textContent = `Planner request failed (${err.message}). Start python -m scripts.console for live /plan.`;
    }
  }

  const presetBox = select("#plan-presets");
  if (presetBox) {
    presetBox.innerHTML = PLAN_PRESETS.map(
      (p, i) => `<button type="button" data-idx="${i}" aria-pressed="${i === 3}">${p.label}</button>`,
    ).join("");
    presetBox.onclick = (e) => {
      const btn = e.target.closest("button[data-idx]");
      if (!btn) return;
      const p = PLAN_PRESETS[Number(btn.dataset.idx)];
      presetBox.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      if (select("#plan-query")) select("#plan-query").value = p.query;
      if (select("#plan-vis")) select("#plan-vis").value = p.vis;
      if (select("#plan-rul")) select("#plan-rul").value = p.rul;
      if (select("#plan-ent")) select("#plan-ent").value = p.ent;
      runPlanner();
    };
  }
  const planForm = select("#plan-form");
  if (planForm) {
    planForm.onsubmit = (e) => {
      e.preventDefault();
      runPlanner();
    };
  }

  // Graph RAG Diagnostic Chatbot (Live GET /kg/stats + POST /diagnose)
  let ragMode = "graphrag";
  const RAG_PRESETS = [
    "T30 HPC Outlet Temperature rise",
    "vib_rms bearing anomaly",
    "Ps30 static pressure drop",
    "bottle surface contamination",
    "rackgear tooth wear",
  ];
  const GNN_DATA = {
    FD001: { engines: 100, acc: "85.7%", mlp: "82.7%", nc: "94.4%", lp: "95.0%", best: "GraphSAGE / GCN" },
    FD002: { engines: 259, acc: "86.0%", mlp: "84.0%", nc: "95.7%", lp: "95.2%", best: "R-GCN / GCN" },
    FD003: { engines: 100, acc: "83.7%", mlp: "82.7%", nc: "94.0%", lp: "93.9%", best: "GAT / GCN" },
    FD004: { engines: 248, acc: "78.6%", mlp: "79.7%", nc: "92.8%", lp: "93.4%", best: "GraphSAGE / GCN" },
  };
  const RETRIEVAL_BARS = [
    ["RRF Fusion (nDCG@5)", 95.4, true],
    ["Calibrated z-mean (nDCG@5)", 95.3, true],
    ["Graph RAG Causal Paths", 97.8, true],
    ["Dense RAG Causal Paths", 94.4, false],
    ["Naive Score Avg (nDCG@5)", 84.3, false],
  ];
  const RL_POLICIES = [
    ["Preventive Threshold (τ=0.22 · 0 ep)", 200.0, "0.000 fail/ep", true],
    ["Double-DQN Scaled (180 ep)", 199.02, "0.000 fail/ep", true],
    ["PPO Actor-Critic (240 ep)", 180.0, "0.333 fail/ep", false],
    ["Tabular Q-Learning (300 ep)", 177.23, "0.000 fail/ep", false],
    ["Reactive Baseline (0 ep)", 80.0, "2.000 fail/ep", false],
  ];

  function escHtml(str) {
    return String(str ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
  }

  function appendChatBubble(role, html) {
    const feed = select("#rag-feed");
    if (!feed) return;
    const div = document.createElement("div");
    div.className = `chat-msg ${role}`;
    div.innerHTML = html;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
  }

  async function runRagQuery(queryText) {
    const q = (queryText || "").trim();
    if (!q) return;
    appendChatBubble("user", `<small class="chat-meta">You · ${escHtml(ragMode)}</small><p>${escHtml(q)}</p>`);
    try {
      const res = await fetch("/diagnose", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Orion": "diagnose" },
        body: JSON.stringify({ query: q, mode: ragMode }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      const paths = (d.causal_paths || []).slice(0, 3).map((p) => `<span class="chat-tag">${escHtml(p)}</span>`).join("");
      const cites = (d.citations || d.top_doc_ids || []).slice(0, 4).map((c) => `<span class="chat-cite">${escHtml(c)}</span>`).join("");
      const fault = d.predicted_fault_mode ? `<b>Fault:</b> ${escHtml(d.predicted_fault_mode)}` : "";
      const proc = d.recommended_procedure ? ` · <b>SOP:</b> ${escHtml(d.recommended_procedure)}` : "";
      appendChatBubble(
        "bot",
        `<small class="chat-meta">ORION ${escHtml(d.mode)} · ${d.num_subgraph_nodes ?? 0} KG nodes</small>` +
        `<p>${escHtml(d.grounded_summary || "No summary returned.")}</p>` +
        (fault || proc ? `<p class="subcopy">${fault}${proc}</p>` : "") +
        (paths ? `<div class="chat-tags">${paths}</div>` : "") +
        (cites ? `<div class="chat-tags">${cites}</div>` : ""),
      );
    } catch (err) {
      appendChatBubble("bot", `<small class="chat-meta">Offline / Error</small><p>Diagnosis failed (${escHtml(err.message)}). Run <code>python -m scripts.console</code> for live Graph RAG.</p>`);
    }
  }

  fetch("/kg/stats")
    .then((r) => (r.ok ? r.json() : null))
    .then((s) => {
      const el = select("#rag-kg-meta");
      if (el && s) el.textContent = `${s.num_nodes} nodes · ${s.num_edges} edges · ${s.backend}`;
    })
    .catch(() => {});

  const ragModeBox = select("#rag-modes");
  if (ragModeBox) {
    ragModeBox.onclick = (e) => {
      const btn = e.target.closest("button[data-mode]");
      if (!btn) return;
      ragMode = btn.dataset.mode;
      ragModeBox.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    };
  }

  const ragPresetBox = select("#rag-presets");
  if (ragPresetBox) {
    ragPresetBox.innerHTML = RAG_PRESETS.map((q) => `<button type="button" data-q="${escHtml(q)}">${escHtml(q)}</button>`).join("");
    ragPresetBox.onclick = (e) => {
      const btn = e.target.closest("button[data-q]");
      if (!btn) return;
      const inp = select("#rag-input");
      if (inp) inp.value = btn.dataset.q;
      runRagQuery(btn.dataset.q);
    };
  }

  const ragForm = select("#rag-form");
  if (ragForm) {
    ragForm.onsubmit = (e) => {
      e.preventDefault();
      const inp = select("#rag-input");
      if (!inp || !inp.value.trim()) return;
      const val = inp.value.trim();
      inp.value = "";
      runRagQuery(val);
    };
  }

  function renderGnnSubset(key) {
    const d = GNN_DATA[key];
    const el = select("#gnn-stats");
    if (!el || !d) return;
    el.innerHTML = [
      ["Best GNN Acc", `${d.acc} (MLP ${d.mlp})`],
      ["Node AUROC", d.nc],
      ["SOP Link Pred", `${d.lp} (MLP 50%)`],
      ["Test Engines", `${d.engines} · ${d.best}`],
    ].map(([k, v]) => `<div class="stat-cell"><small>${k}</small><b>${v}</b></div>`).join("");
  }

  const gnnBox = select("#gnn-subsets");
  if (gnnBox) {
    gnnBox.innerHTML = Object.keys(GNN_DATA)
      .map((k, i) => `<button type="button" data-sub="${k}" aria-pressed="${i === 0}">${k}</button>`)
      .join("");
    gnnBox.onclick = (e) => {
      const btn = e.target.closest("button[data-sub]");
      if (!btn) return;
      gnnBox.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderGnnSubset(btn.dataset.sub);
    };
    renderGnnSubset("FD001");
  }

  const fusBars = select("#fusion-bars");
  if (fusBars) {
    fusBars.innerHTML = RETRIEVAL_BARS.map(
      ([lbl, val, hi]) =>
        `<div class="mini-bar-row"><span>${lbl}</span><div class="mini-track"><i style="width:${val}%" class="${hi ? "hi" : ""}"></i></div><b>${val.toFixed(1)}%</b></div>`,
    ).join("");
  }

  const rlBars = select("#rl-bars");
  if (rlBars) {
    rlBars.innerHTML = RL_POLICIES.map(
      ([lbl, val, note, hi]) =>
        `<div class="mini-bar-row"><span>${lbl}</span><div class="mini-track"><i style="width:${(val / 200) * 100}%" class="${hi ? "hi" : ""}"></i></div><b>${val.toFixed(1)} · ${note}</b></div>`,
    ).join("");
  }

  renderCategoryViews();
  renderRecordedRul();
  runPlanner();
  runRagQuery("T30 HPC Outlet Temperature rise");
})();