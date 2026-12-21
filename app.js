// Project page: controller player (video + synced force trace), video wall, RMSE bars, paper pages, copy button.
const CTRL = [
  { id: "C0", color: "#1f77b4", name: "Baseline admittance", potato: 10,
    what: "Hand-tuned admittance law (M = 6 kg, D = 1000 N·s/m) that turns the force error into a position offset. It has no model of the 16 ms delay.",
    watch: ["The force fluctuates most in the long middle cuts (cut RMSE up to 2.14 N).",
            "Every cut runs above the target: the mean force is 0.37 N too high."],
    m: { rmse: 1.87, bias: -0.37, std: 1.83, hold: 45, cuts: 7, vs: null } },
  { id: "C2", color: "#14a085", name: "Pole placement + observer", short: "Pole placement", potato: 8,
    what: "Finite-spectrum pole placement with a current observer: pole pair at 2 Hz (ζ 0.8), observer at 10 Hz. The gain on past inputs predicts the state over the delay.",
    watch: ["The short sloped cuts 2–3 run slightly low (about 14.6 N).",
            "The long cuts settle at 15 N; over the run the mean error is +0.02 N."],
    m: { rmse: 1.47, bias: 0.02, std: 1.47, hold: 54, cuts: 7, vs: -21 } },
  { id: "C3", color: "#e69f00", name: "LQR", potato: 8,
    what: "LQR from the Riccati equation with Bryson weights, a 6 Hz Luenberger observer and a weak integral weight, the fastest setting that met the margin rules.",
    watch: ["The force drops below the target in cuts 2–4: the short cut 2 (7.3 mm, 8.5° slope) averages 11.2 N.",
            "Its median cut RMSE (1.43 N) is like the others; those drops set the total."],
    m: { rmse: 2.15, bias: 0.51, std: 2.09, hold: 55, cuts: 7, vs: 15 } },
  { id: "C4", color: "#e377c2", name: "LQG (Kalman filter)", potato: 9,
    what: "The LQR gain with a steady-state Kalman filter. The process noise σw = 3×10⁻⁶ m is chosen by the vector margin, not by the identification residual.",
    watch: ["Eight cuts with mean forces of 14.7–15.3 N.",
            "Cut RMSE 1.18–1.73 N, highest in the long middle cuts."],
    m: { rmse: 1.53, bias: -0.07, std: 1.52, hold: 54, cuts: 8, vs: -18 } },
  { id: "C5", color: "#2ca02c", name: "LQG + time-delay DOB", potato: 9,
    what: "C4 plus a time-delay disturbance observer with a 1 Hz Q-filter. From 4 Hz on, the delay makes the nominal loop unstable.",
    watch: ["The most even run: cut means of 15.0–15.2 N (except the 3.8 mm last cut).",
            "Cut RMSE 1.28–1.57 N; the lowest total RMSE, 22 % below C0."],
    m: { rmse: 1.46, bias: -0.04, std: 1.46, hold: 51, cuts: 8, vs: -22 } },
];
const RUNS = window.RUNS || {};
const $ = (s) => document.querySelector(s);
const RATE = 2;  // playback speed of the robot videos (times shown stay real seconds)
const fmt = (v, d = 2) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);

// ---------------------------------------------------------------- player
const vid = $("#mainvid"), canvas = $("#trace"), ctx = canvas.getContext("2d");
let cur = CTRL[4];

function tabs() {
  const el = $("#tabs");
  CTRL.forEach((c) => {
    const b = document.createElement("button");
    b.className = "tab"; b.style.setProperty("--c", c.color); b.setAttribute("role", "tab");
    b.innerHTML = `<span class="badge">${c.id}</span><span class="tname">${c.short || c.name}</span><span class="tval">${c.m.rmse.toFixed(2)} N</span>`;
    b.onclick = () => select(c, true);
    c.tab = b; el.appendChild(b);
  });
}

function select(c, play) {
  cur = c;
  CTRL.forEach((x) => x.tab.classList.toggle("on", x === c));
  document.querySelector("#player").style.setProperty("--c", c.color);
  vid.poster = `media/${c.id}.jpg`;
  vid.src = `media/${c.id}.mp4`;
  vid.defaultPlaybackRate = vid.playbackRate = RATE;
  if (play) vid.play().catch(() => {});
  const m = c.m;
  $("#desc").innerHTML = `
    <div class="dhead"><span class="badge">${c.id}</span><h3>${c.name}</h3></div>
    <p>${c.what}</p>
    <h5>What to watch</h5>
    <ul>${c.watch.map((w) => `<li>${w}</li>`).join("")}</ul>
    <div class="metrics">
      <div><b>${m.rmse.toFixed(2)}</b><span>RMSE [N]</span></div>
      <div><b>${fmt(m.bias)}</b><span>mean error [N]</span></div>
      <div><b>${m.std.toFixed(2)}</b><span>σ<sub>f</sub> [N]</span></div>
      <div><b>${m.hold} %</b><span>|e| ≤ 1 N</span></div>
      <div><b>${m.cuts}</b><span>cuts · potato #${c.potato}</span></div>
      <div><b class="${m.vs == null ? "" : m.vs < 0 ? "good" : "bad"}">${m.vs == null ? "baseline" : fmt(m.vs, 0) + " %"}</b><span>RMSE vs C0</span></div>
    </div>`;
  draw();
}

const YMAX = 25, PAD = { l: 34, r: 10, t: 16, b: 22 };
function geom() {
  const run = RUNS[cur.id];
  const tmax = vid.duration && isFinite(vid.duration) ? vid.duration : run ? run.f.length * run.dt - run.offset : 140;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  return { run, tmax, W, H, x: (t) => PAD.l + (t / tmax) * (W - PAD.l - PAD.r), y: (f) => PAD.t + (1 - f / YMAX) * (H - PAD.t - PAD.b) };
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr; canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const g = geom(), { run } = g;
  ctx.clearRect(0, 0, g.W, g.H);
  ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle";
  // grid
  ctx.strokeStyle = "#e6e9ef"; ctx.fillStyle = "#7a8394"; ctx.lineWidth = 1;
  for (const f of [0, 5, 10, 15, 20, 25]) {
    ctx.beginPath(); ctx.moveTo(PAD.l, g.y(f)); ctx.lineTo(g.W - PAD.r, g.y(f)); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(f, PAD.l - 6, g.y(f));
  }
  ctx.textAlign = "center";
  for (let t = 0; t <= g.tmax; t += 20) ctx.fillText(t + " s", g.x(t), g.H - 8);
  if (!run) return;
  // cut bands
  for (const c of run.cuts) {
    const a = g.x(c.t0 - run.offset), b = g.x(c.t1 - run.offset);
    ctx.fillStyle = cur.color + "26"; ctx.fillRect(a, PAD.t, b - a, g.H - PAD.t - PAD.b);
    ctx.fillStyle = "#5b6475"; ctx.fillText(c.cut, (a + b) / 2, PAD.t - 7);
  }
  // target
  ctx.setLineDash([5, 4]); ctx.strokeStyle = "#1d2330"; ctx.beginPath();
  ctx.moveTo(PAD.l, g.y(15)); ctx.lineTo(g.W - PAD.r, g.y(15)); ctx.stroke(); ctx.setLineDash([]);
  // force
  ctx.strokeStyle = cur.color; ctx.lineWidth = 1.3; ctx.beginPath();
  run.f.forEach((f, i) => {
    const t = i * run.dt - run.offset;
    if (t < 0 || t > g.tmax) return;
    const X = g.x(t), Y = g.y(Math.max(-1, Math.min(YMAX, f)));
    i && t > 0 ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
  });
  ctx.stroke();
  // playhead
  const ph = g.x(vid.currentTime || 0);
  ctx.strokeStyle = "#1d2330"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(ph, PAD.t); ctx.lineTo(ph, g.H - PAD.b); ctx.stroke();
  ctx.fillStyle = "#1d2330"; ctx.beginPath(); ctx.arc(ph, PAD.t, 4, 0, 2 * Math.PI); ctx.fill();
  readout(run);
}

function readout(run) {
  const tl = (vid.currentTime || 0) + run.offset, i = Math.round(tl / run.dt);
  const f = run.f[Math.max(0, Math.min(run.f.length - 1, i))];
  $("#ro-time").textContent = (vid.currentTime || 0).toFixed(1) + " s";
  $("#ro-force").textContent = f.toFixed(1) + " N";
  const c = run.cuts.find((c) => tl >= c.t0 && tl <= c.t1);
  const st = $("#ro-state");
  st.textContent = c ? `Cut ${c.cut} · cutting · ${c.len} mm` : f > 0.5 ? "contact" : "travel";
  st.classList.toggle("cut", !!c);
}

canvas.addEventListener("click", (e) => {
  const g = geom(), r = canvas.getBoundingClientRect();
  const t = ((e.clientX - r.left - PAD.l) / (g.W - PAD.l - PAD.r)) * g.tmax;
  if (t >= 0 && t <= g.tmax) { vid.currentTime = t; vid.play().catch(() => {}); }
});
let raf = 0;
const loop = () => { draw(); raf = vid.paused ? 0 : requestAnimationFrame(loop); };
vid.addEventListener("play", () => { if (!raf) raf = requestAnimationFrame(loop); });
vid.addEventListener("loadedmetadata", () => { vid.playbackRate = RATE; });
["seeked", "loadedmetadata", "pause", "timeupdate"].forEach((e) => vid.addEventListener(e, () => { if (!raf) draw(); }));
window.addEventListener("resize", draw);

// ---------------------------------------------------------------- video wall
function wall() {
  const el = $("#wall");
  CTRL.forEach((c) => {
    const f = document.createElement("figure");
    f.className = "tile"; f.style.setProperty("--c", c.color);
    f.innerHTML = `<video muted playsinline preload="none" poster="media/${c.id}.jpg" src="media/${c.id}.mp4"></video>
      <figcaption><span class="badge">${c.id}</span>${c.name}<span class="num">${c.m.rmse.toFixed(2)} N</span></figcaption>`;
    const tv = f.querySelector("video");
    tv.defaultPlaybackRate = tv.playbackRate = RATE;
    tv.addEventListener("loadedmetadata", () => { tv.playbackRate = RATE; });
    tv.onclick = () => { tv.paused ? tv.play() : tv.pause(); };
    el.appendChild(f);
  });
  $("#playall").onclick = () => {
    const vs = [...el.querySelectorAll("video")];
    const go = vs.some((v) => v.paused);
    vs.forEach((v) => { if (go) { v.currentTime = 0; v.play().catch(() => {}); } else v.pause(); });
    $("#playall").lastChild.textContent = go ? "Pause all" : "Play all together";
  };
}

// ---------------------------------------------------------------- RMSE bars
function bars() {
  const el = $("#bars"), max = 2.4;
  CTRL.forEach((c) => {
    const d = document.createElement("div");
    d.className = "bar"; d.style.setProperty("--c", c.color);
    d.innerHTML = `<span class="blabel"><b>${c.id}</b> ${c.name}</span>
      <span class="btrack"><span class="bfill" style="width:${(c.m.rmse / max) * 100}%"></span>
      <span class="bref" style="left:${(1.87 / max) * 100}%"></span></span>
      <span class="bval">${c.m.rmse.toFixed(2)} N <em class="${c.m.vs == null ? "" : c.m.vs < 0 ? "good" : "bad"}">${c.m.vs == null ? "" : fmt(c.m.vs, 0) + " %"}</em></span>`;
    el.appendChild(d);
  });
}

// ---------------------------------------------------------------- paper pages
function pages() {
  const el = $("#pages");
  for (let p = 1; p <= 12; p++) {
    const a = document.createElement("a");
    a.href = `report.pdf#page=${p}`; a.className = "page";
    a.innerHTML = `<img src="fig/page-${String(p).padStart(2, "0")}.jpg" alt="Report page ${p}" loading="lazy"><span>${p}</span>`;
    el.appendChild(a);
  }
  $("#readpdf").onclick = () => {
    const v = $("#pdfview"), f = v.querySelector("iframe");
    if (v.hidden) f.src = "report.pdf";
    v.hidden = !v.hidden;
    $("#readpdf").textContent = v.hidden ? "Read here" : "Close reader";
  };
}

document.querySelectorAll(".copy").forEach((b) => (b.onclick = () => {
  navigator.clipboard.writeText($("#" + b.dataset.copy).innerText).then(() => {
    b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1500);
  });
}));

tabs(); select(cur, false); wall(); bars(); pages();
