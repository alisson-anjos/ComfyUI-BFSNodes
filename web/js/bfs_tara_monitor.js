import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// Kernel speed card: measured on the first block of the last run. Fastest first, unavailable kernels last.
export const isSparse = name => name === "spark-attn" || name === "sol-attn";
export function kernelView(kernels) {
  const timed = kernels.filter(k => k.ms != null).sort((a, b) => a.ms - b.ms);
  const used = kernels.find(k => k.used), slowest = timed.at(-1), measured = used?.ms != null;
  const gain = measured && slowest !== used ? slowest.ms / used.ms : 1;
  return {
    headline: used ? `Using ${used.name}` : "No kernel measured",
    detail: used && !measured ? used.note : gain >= 1.05 ? `${gain.toFixed(1)}× faster than ${slowest.name}` : "",
    // Set by the user: there is nothing to compare.
    chosen: used && !measured ? { full: !isSparse(used.name) } : null,
    rows: timed.map(k => ({ name: k.name, used: Boolean(k.used), full: !isSparse(k.name), width: Math.max(4, 100 * k.ms / slowest.ms),
                            time: `${k.ms.toFixed(1)} ms`, memory: k.extra_mb == null ? "" : `${Math.round(k.extra_mb)} MB` })),
    missing: kernels.filter(k => k.ms == null && !k.used).map(k => ({ name: k.name, note: k.note || "not available", detail: k.detail || "" })),
  };
}
const element = (tag, css, text = "") => Object.assign(document.createElement(tag), { textContent: text, style: css });
export function renderKernels(body, info, data) {
  const view = kernelView(data.kernels);
  info.textContent = `${data.rows.toLocaleString("en-US")} tokens · per block`;
  const grid = "display:grid;grid-template-columns:108px 1fr 66px 52px 56px;gap:7px;align-items:center;";
  const top = element("div", "display:flex;align-items:baseline;gap:8px;margin:2px 0 6px");
  top.append(element("span", "color:#4fe3ce;font-size:15px;font-weight:600", view.headline),
             element("span", "color:#a9bad8", view.detail));
  if (view.chosen) {
    const note = element("div", "color:#b9c7e6;line-height:1.5;margin-top:4px");
    note.append(element("span", `font-weight:600;color:${view.chosen.full ? "#4fe3ce" : "#ffb35c"}`, view.chosen.full ? "Full (dense) attention. " : "Sparse (approximate) attention. "),
                "This kernel was set on the node, so the others were not measured. Use auto to compare them.");
    return body.replaceChildren(top, note);
  }
  const head = element("div", grid + "color:#7186b5;font-size:10px;height:14px;white-space:nowrap");
  head.append(element("span", "", "Kernel"), element("span", "", "Speed"), element("span", "", "Attention"),
              element("span", "text-align:right", "Time"), element("span", "text-align:right", view.rows.some(k => k.memory) ? "Extra VRAM" : ""));
  head.lastChild.style.whiteSpace = "nowrap"; head.lastChild.style.direction = "rtl";
  const rows = view.rows.map(k => {
    const row = element("div", grid + `height:20px;${k.used ? "color:#fff;font-weight:600" : "color:#b9c7e6"}`);
    const track = element("span", "height:7px;background:#18223c;border-radius:4px;overflow:hidden");
    track.append(element("span", `display:block;height:100%;border-radius:4px;width:${k.width}%;background:${k.used ? "#4fe3ce" : "#4d6194"}`));
    row.append(element("span", "white-space:nowrap", `${k.used ? "✓ " : ""}${k.name}`), track,
               Object.assign(element("span", `font-size:10px;font-weight:600;color:${k.full ? "#4fe3ce" : "#ffb35c"}`, k.full ? "full" : "sparse"),
                 { title: k.full ? "Full (dense): computes the whole attention." : "Sparse (approximate): skips part of the attention, so the result changes." }),
               element("span", "text-align:right;font-variant-numeric:tabular-nums", k.time),
               element("span", "text-align:right;font-variant-numeric:tabular-nums", k.memory));
    return row;
  });
  const missing = view.missing.map(k => {
    const row = element("div", "display:grid;grid-template-columns:122px 1fr;gap:8px;height:18px;align-items:center;color:#8391b3");
    const note = element("span", "white-space:nowrap;overflow:hidden;text-overflow:ellipsis", k.note);
    note.title = k.detail || k.note;
    row.append(element("span", "", k.name), note);
    return row;
  });
  body.replaceChildren(top, head, ...rows, ...missing);
}
// Inference metrics: time and memory of the sampler run.
export function duration(seconds) {
  if (seconds == null) return "–";
  if (seconds < 59.95) return `${seconds.toFixed(1)} s`;
  const whole = Math.round(seconds), h = Math.floor(whole / 3600), m = Math.floor(whole / 60) % 60;
  return h ? `${h} h ${m} min` : `${m} min ${whole % 60} s`;
}
export function metricsView(run, elapsed = run.elapsed) {
  const gb = bytes => (bytes / 1024 ** 3).toFixed(1), memory = (used, total) => used == null ? "–" : `${gb(used)} / ${gb(total)} GB`;
  const running = run.state === "running", left = run.steps - run.step;
  // Time since the last step counts toward the current one.
  const eta = running && run.step_seconds != null ? Math.max(0, left * run.step_seconds - (elapsed - run.elapsed)) : null;
  return {
    status: running ? (run.step ? `Step ${run.step} of ${run.steps} done` : "Loading and first step") : run.state === "finished" ? "✓ Finished" : "Stopped",
    size: run.width ? `${run.width}×${run.height} · ${run.frames} frames · ${run.video_seconds.toFixed(1)} s` : "",
    cells: [
      ["Total time", duration(elapsed), "The whole sampler run, with model loading. Text encoding and video decoding are not included."],
      running ? ["Time left", eta == null ? "–" : `~${duration(eta)}`, "Estimate from the average step."]
              : ["Per second of video", run.state === "finished" && run.video_seconds ? duration(run.elapsed / run.video_seconds) : "–", "Total time divided by the length of the video."],
      ["Per step", duration(run.step_seconds), "Average without the first step."],
      ["First step", duration(run.first_step), "Slower: it also loads the model and measures the kernels."],
      ["Peak VRAM", memory(run.vram, run.vram_total), "Highest use of the whole GPU, other programs included. ComfyUI keeps models loaded while there is room, so a high value is normal."],
      ["Peak RAM", memory(run.ram, run.ram_total), "Highest use of system memory, other programs included."],
    ],
  };
}
const attentionKind = name => isSparse(name) ? "sparse, approximate" : "full, dense";
// Attention kernels that ran, by share of the calls: sparse attention can cover only some blocks and steps.
export function attentionText(run, short = false) {
  const all = run.attention || [], total = all.reduce((a, [, n]) => a + n, 0);
  return all.map(([name, n]) => `${name} (${short ? attentionKind(name).split(",")[0] : attentionKind(name)})${all.length > 1 ? ` ${Math.round(100 * n / total)}%` : ""}`).join(" + ");
}
// Markdown text: a title and a code block, so the columns stay aligned.
export function metricsText(run, sync) {
  const view = metricsView(run), cell = name => view.cells.find(c => c[0] === name)?.[1], s = run.settings || {}, extra = [];
  if (s.blocks && (s.blocks[0] > 0 || s.blocks[1] < 49)) extra.push(`blocks ${s.blocks[0]}-${s.blocks[1]}`);
  if (s.reference_token_drop) extra.push(`token drop ${s.reference_token_drop}`);
  if (s.structure_guidance > 1) extra.push(`structure guidance ${s.structure_guidance}`);
  const rows = [
    ["Video", view.size], ["GPU", (run.gpu || "").replace(/^NVIDIA (GeForce )?/, "")],
    ["Total time", `${cell("Total time")}${run.state === "finished" && run.video_seconds ? ` (${cell("Per second of video")} per second of video)` : ""}`],
    ["Steps", `${run.step} of ${run.steps}, ${cell("Per step")} each (first ${cell("First step")})`],
    ["Peak VRAM", run.vram == null ? "" : cell("Peak VRAM")], ["Peak RAM", run.ram == null ? "" : cell("Peak RAM")],
    ["Attention", attentionText(run)],
    ["Guide sync", sync ? `${sync.before}% -> ${sync.after}% on the right moment` : ""],
    ["TARA", s.strength == null ? "" : [`strength ${s.strength}`, s.reference_mode, `mass ${s.reference_mass}`, `sparse ${s.sparse_attention}`, ...extra].join(", ")],
    ["Version", run.package],
  ].filter(([, value]) => value);
  return `**TARA-H3 · Inference metrics**${run.state === "finished" ? "" : ` (${run.state})`}\n\`\`\`\n${rows.map(([name, value]) => name.padEnd(12) + value).join("\n")}\n\`\`\``;
}
export async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* only allowed on localhost and https */ }
  const area = Object.assign(document.createElement("textarea"), { value: text, style: "position:fixed;opacity:0" });
  document.body.append(area); area.select();
  try { return document.execCommand("copy"); } finally { area.remove(); }
}
export function renderMetrics(body, info, run, elapsed, previous) {
  const view = metricsView(run, elapsed);
  info.textContent = view.status;
  const cells = element("div", "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px");
  cells.append(...view.cells.map(([name, value, help]) => {
    const cell = element("div", "background:#111a31;border-radius:8px;padding:5px 9px;white-space:nowrap;overflow:hidden");
    cell.title = help;
    cell.append(element("div", "color:#8ea3d8;font-size:10px", name),
                element("div", "color:#fff;font-size:14px;font-weight:600;font-variant-numeric:tabular-nums", value));
    return cell;
  }));
  const line = text => element("div", "color:#8ea3d8;font-size:10px;margin-top:6px;height:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis", text);
  const attention = attentionText(run, true);
  body.replaceChildren(cells, line(view.size), line(attention && `Attention: ${attention}`), line(previous ? `Previous run: ${duration(previous.elapsed)}${previous.width ? ` · ${metricsView(previous).size}` : ""}` : ""));
}
// Block activity: one column per block, updated while the model runs.
export function addBlocks(state, data) {
  if (state.total !== data.total) state.values = {};
  if (data.state === "start") state.fresh = new Set();
  state.total = data.total; state.range = data.range; state.running = data.state !== "end";
  for (const [block, ...values] of data.blocks) { state.values[block] = values; state.fresh.add(block); state.current = block; }
  if (!state.running) state.current = null;
}
export function blocksView(state) {
  const measured = Object.entries(state.values || {}).map(([block, v]) => ({ block: Number(block), share: v[1], before: v[2], after: v[3] }));
  const most = Math.max(...measured.map(b => b.share), 1e-6), best = pick => measured.reduce((a, b) => a && pick(a) >= pick(b) ? a : b, null);
  return {
    columns: Array.from({ length: state.total || 50 }, (_, i) => {
      const b = measured.find(m => m.block === i), off = state.range ? i < state.range[0] || i > state.range[1] : false;
      return { off, current: state.current === i, old: Boolean(state.running && b && !state.fresh.has(i)),
               height: b && !off ? Math.max(4, 100 * b.share / most) : 0, before: b && !off ? b.before : null, after: b && !off ? b.after : null,
               help: off ? `Block ${i}: TARA is off here` : !b ? `Block ${i}: waiting` :
                 `Block ${i}: ${Math.round(100 * b.share)}% of its attention on the guide. On the right moment: ${Math.round(100 * b.before)}% without TARA, ${Math.round(100 * b.after)}% with TARA (${b.after >= b.before ? "+" : ""}${Math.round(100 * (b.after - b.before))})` };
    }),
    text: measured.length ? `Looks at the guide most: block ${best(b => b.share).block}. Helped most by TARA: block ${best(b => b.after - b.before).block}.` : "",
  };
}
export function renderBlocks(body, info, state) {
  const view = blocksView(state);
  info.textContent = state.current != null ? `Block ${state.current} of ${state.total - 1}` : state.running ? "Running" : "✓ Finished";
  if (!body.columns || body.columns.length !== view.columns.length) {
    const row = (height, extra = "") => element("div", `display:grid;grid-template-columns:repeat(${view.columns.length},1fr);gap:1px;height:${height}px;${extra}`);
    const label = (text, color) => element("div", `color:${color};font-size:10px;line-height:13px;margin-top:4px`, text);
    const bars = row(44, "align-items:end"), before = row(12), after = row(12), axis = row(12, "color:#7186b5;font-size:9px;margin-top:2px");
    body.columns = view.columns.map((_, i) => {
      const slot = element("div", "height:100%;display:flex;align-items:end;border-radius:2px"), bar = element("div", "width:100%;border-radius:2px 2px 0 0;transition:height .25s");
      const a = element("div", "border-radius:2px;transition:background .25s"), b = element("div", "border-radius:2px;transition:background .25s");
      slot.append(bar); bars.append(slot); before.append(a); after.append(b);
      axis.append(element("span", "width:0;white-space:nowrap", i % 10 === 0 ? `B${String(i).padStart(2, "0")}` : ""));
      return { slot, bar, a, b };
    });
    body.note = element("div", "color:#a9bad8;font-size:10px;margin-top:4px;height:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis");
    body.replaceChildren(label("Attention on the guide", "#dce6ff"), bars, label("On the right moment, without TARA", "#ff9a6b"), before,
                         label("On the right moment, with TARA", "#4fe3ce"), after, axis, body.note);
  }
  const heat = (rgb, value) => value == null ? "#18223c" : `rgba(${rgb},${(.12 + .88 * value).toFixed(2)})`;
  view.columns.forEach((c, i) => {
    const { slot, bar, a, b } = body.columns[i];
    slot.title = a.title = b.title = c.help;
    slot.style.background = c.current ? "#ffffff40" : c.off ? "transparent" : "#131c33";
    bar.style.height = `${c.height}%`; bar.style.background = c.current ? "#fff" : "#6f8cff";
    a.style.background = c.off ? "#10172a" : heat("255,154,107", c.before); b.style.background = c.off ? "#10172a" : heat("79,227,206", c.after);
    // Values of the previous step stay visible, dimmed, until this step reaches the block.
    for (const part of [bar, a, b]) part.style.opacity = c.old ? .45 : 1;
  });
  body.note.textContent = view.text;
}
// Live view: where each moment of the output looks in the guide, without TARA and with it.
export function liveView(state) {
  const total = state.total || 0, at = i => (i + .5) / total;
  const parts = Object.values(state.windows || {}), mean = pick => parts.reduce((a, p) => a + pick(p), 0) / (parts.length || 1);
  const lines = Object.entries(state.moments || {}).map(([i, m]) => ({ x: at(Number(i)), native: at(m.native), tara: at(m.tara) }));
  return { lines, ready: parts.length > 0, before: Math.round(100 * mean(p => p.on_time[0])), after: Math.round(100 * mean(p => p.on_time[1])),
           share: mean(p => p.share[0]) };
}
// Share of attention on the guide after reference_mass; `native` is the share at mass 1.
export const guideShare = (native, mass) => mass * native / (1 - native + mass * native);
// Ruler position in %: 1 is the middle, 0.25 and below the left end, 4 the right end.
export const massPosition = mass => Math.min(100, Math.max(0, 50 + 50 * Math.log(mass) / Math.log(4)));
export function addLive(state, data) {
  if (state.total !== data.total) { state.moments = {}; state.windows = {}; }
  state.total = data.total; state.step = data.step; state.steps = data.steps; state.active = [data.index[0], data.index.at(-1)];
  state.windows[data.index[0]] = { on_time: data.on_time, share: data.share };
  data.index.slice(0, data.tara.length).forEach((i, k) => { state.moments[i] = { native: data.index[data.native[k]], tara: data.index[data.tara[k]] }; });
}
const panels = new Map();
api.addEventListener("bfs-tara-monitor", ({ detail }) => {
  const panel = panels.get(String(detail.node));
  if (panel) panel.update(detail);
});
app.registerExtension({
  name: "BFS.TARA.LivePolicyMonitor",
  async beforeRegisterNodeDef(type, data) {
    if (data.name !== "BFSMiniMaxH3NativeTemporal") return;
    const created = type.prototype.onNodeCreated;
    type.prototype.onNodeCreated = function () {
      const result = created?.apply(this, arguments);
      const node = this;
      const host = document.createElement("div");
      host.style.cssText = "background:#0b1020;color:#dce6ff;border:1px solid #293854;border-radius:12px;padding:12px;box-sizing:border-box;font:12px system-ui;width:100%;height:100%;overflow:hidden";
      host.innerHTML = `<div style="display:flex;justify-content:space-between;gap:8px"><b>TARA · Guide sync</b><span class="step" style="color:#8ea3d8">Waiting for a run</span></div>
        <div style="height:3px;background:#18223c;border-radius:2px;margin:7px 0 8px;overflow:hidden"><div class="progress" style="height:100%;width:0;background:#4fe3ce;transition:width .4s"></div></div>
        <div class="message" style="font-size:14px;font-weight:600;margin-bottom:8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">TARA keeps your video in time with the guide</div>
        <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px"><div style="background:#111a31;border:1px solid #ff9a6b55;border-radius:10px;padding:8px 9px">
            <div style="display:flex;justify-content:space-between;align-items:baseline"><b style="color:#ff9a6b">Without TARA</b><b class="before" style="font-size:19px;color:#ff9a6b">–</b></div>
            <div style="color:#8ea3d8;font-size:10px;text-align:right;margin:-2px 0 5px">on the right moment</div>
            <div class="guide" style="display:flex;height:26px;border-radius:4px;overflow:hidden;background:#22305a"></div>
            <canvas class="before-lines" style="width:100%;height:74px;display:block"></canvas>
            <div style="position:relative;height:9px;border-radius:4px;background:#1b2748;overflow:hidden"><div class="done" style="position:absolute;inset:0;width:0;background:#ff9a6b;opacity:.75;transition:width .4s"></div></div></div><div style="background:#111a31;border:1px solid #4fe3ce55;border-radius:10px;padding:8px 9px">
            <div style="display:flex;justify-content:space-between;align-items:baseline"><b style="color:#4fe3ce">With TARA</b><b class="after" style="font-size:19px;color:#4fe3ce">–</b></div>
            <div style="color:#8ea3d8;font-size:10px;text-align:right;margin:-2px 0 5px">on the right moment</div>
            <div class="guide" style="display:flex;height:26px;border-radius:4px;overflow:hidden;background:#22305a"></div>
            <canvas class="after-lines" style="width:100%;height:74px;display:block"></canvas>
            <div style="position:relative;height:9px;border-radius:4px;background:#1b2748;overflow:hidden"><div class="done" style="position:absolute;inset:0;width:0;background:#4fe3ce;opacity:.75;transition:width .4s"></div></div></div></div>
        <div style="color:#a9bad8;font-size:11px;line-height:1.4;margin-top:8px"><b style="color:#dce6ff">Top:</b> the guide. <b style="color:#dce6ff">Bottom:</b> your video. Each line shows which part of the guide that moment follows. <b style="color:#dce6ff">Straight lines = same timing.</b></div>
        <div style="background:#111a31;border:1px solid #293854;border-radius:10px;padding:8px 9px;margin-top:8px">
          <div style="display:flex;justify-content:space-between;align-items:baseline"><b class="mass-word" style="color:#4fe3ce;font-size:13px"></b><span style="color:#8ea3d8;font-size:11px">reference_mass <b class="mass" style="color:#dce6ff"></b></span></div>
          <div style="position:relative;height:16px;border-radius:8px;background:#1b2748;margin:9px 0 6px;overflow:hidden">
            <div class="mass-fill" style="position:absolute;top:0;bottom:0;overflow:hidden;white-space:nowrap;font:700 13px/15px system-ui;letter-spacing:3px;color:#0b1020;transition:left .25s,width .25s"></div>
            <div style="position:absolute;left:50%;top:0;bottom:0;width:2px;margin-left:-1px;background:#dce6ff"></div></div>
          <div style="display:grid;grid-template-columns:1fr auto 1fr;font-size:11px"><b class="mass-left">◀ Your prompt</b><span style="color:#8ea3d8;font-size:10px">normal</span><b class="mass-right" style="text-align:right">The guide ▶</b></div>
          <div class="mass-text" style="color:#8ea3d8;font-size:10px;margin-top:5px"></div></div>`;
      const kernelHost = document.createElement("div");
      kernelHost.style.cssText = "background:#0b1020;color:#dce6ff;border:1px solid #293854;border-radius:12px;padding:10px 12px;box-sizing:border-box;font:11px system-ui;width:100%;height:100%;overflow:hidden";
      const kernelTitle = document.createElement("div"), kernelBody = document.createElement("div");
      kernelTitle.style.cssText = "display:flex;justify-content:space-between;margin-bottom:4px;font-size:12px";
      const kernelName = document.createElement("b"), kernelInfo = document.createElement("span");
      kernelName.textContent = "TARA · Kernel speed"; kernelInfo.style.color = "#8ea3d8";
      kernelTitle.append(kernelName, kernelInfo); kernelHost.append(kernelTitle, kernelBody);
      kernelBody.textContent = "The first run measures every kernel on this GPU and picks the fastest one.";
      const metricsHost = document.createElement("div"), metricsTitle = document.createElement("div"), metricsBody = document.createElement("div");
      metricsHost.style.cssText = kernelHost.style.cssText; metricsTitle.style.cssText = kernelTitle.style.cssText;
      const metricsName = document.createElement("b"), metricsInfo = document.createElement("span");
      metricsName.textContent = "TARA · Inference metrics"; metricsInfo.style.cssText = "color:#8ea3d8;margin-left:auto";
      const copy = element("button", "display:none;background:none;border:0;padding:0 2px;color:#8ea3d8;cursor:pointer;margin-left:8px;line-height:0");
      const icon = shape => `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${shape}</svg>`;
      const icons = { copy: icon('<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/>'), done: icon('<path d="M5 13l5 5L20 7"/>'), failed: icon('<path d="M6 6l12 12M18 6L6 18"/>') };
      copy.innerHTML = icons.copy; copy.ariaLabel = "Copy metrics";
      copy.type = "button"; copy.title = "Copy metrics";
      copy.addEventListener("pointerdown", e => e.stopPropagation());
      copy.addEventListener("click", async e => {
        e.stopPropagation();
        const shown = liveView(live), ok = await copyText(metricsText(run, shown.ready ? shown : null));
        copy.innerHTML = ok ? icons.done : icons.failed; copy.style.color = ok ? "#4fe3ce" : "#ff9a6b";
        setTimeout(() => { copy.innerHTML = icons.copy; copy.style.color = "#8ea3d8"; }, 1500);
      });
      metricsTitle.append(metricsName, metricsInfo, copy); metricsHost.append(metricsTitle, metricsBody);
      metricsBody.textContent = "Time and memory appear here during the next run.";
      let run = null, previousRun = null, runAt = 0, clock = 0, showMetrics = false;
      function drawMetrics() {
        if (!run || !showMetrics) return;
        const waited = run.state === "running" ? (performance.now() - runAt) / 1000 : 0;
        copy.style.display = run.state === "running" ? "none" : "";
        renderMetrics(metricsBody, metricsInfo, run, run.elapsed + waited, previousRun);
      }
      function updateMetrics(data) {
        if (data.state === "running" && data.step === 0 && run?.state === "finished") previousRun = run;
        run = data; runAt = performance.now();
        clearInterval(clock);
        if (data.state === "running" && !removed) clock = setInterval(drawMetrics, 500);
        drawMetrics();
      }
      const blocksHost = document.createElement("div"), blocksTitle = document.createElement("div"), blocksBody = document.createElement("div");
      blocksHost.style.cssText = kernelHost.style.cssText; blocksTitle.style.cssText = kernelTitle.style.cssText;
      const blocksName = document.createElement("b"), blocksInfo = document.createElement("span"), blocks = { values: {}, fresh: new Set() };
      blocksName.textContent = "TARA · Block activity"; blocksInfo.style.color = "#8ea3d8";
      blocksTitle.append(blocksName, blocksInfo); blocksHost.append(blocksTitle, blocksBody);
      blocksBody.textContent = "Each block of the model lights up here while it runs.";
      let showBlocks = false, asked = false;
      // The server measures the blocks only while this switch is on.
      function askBlocks() {
        if (!showBlocks && !asked) return;
        asked = showBlocks;
        api.fetchApi("/bfs/tara/block_activity", { method: "POST", headers: { "Content-Type": "application/json" },
                     body: JSON.stringify({ node: String(node.id), on: showBlocks }) }).catch(() => {});
      }
      api.addEventListener("execution_start", askBlocks);
      const lanes = [["before", "native", "#ff9a6b"], ["after", "tara", "#4fe3ce"]];
      let raf = 0, removed = false, last = 0, visible = true;
      const live = { moments: {}, windows: {} }, find = name => host.querySelector("." + name);
      function draw(now) {
        if (removed || !visible) return;
        raf = requestAnimationFrame(draw);
        if (now - last < 50 || !host.isConnected || document.hidden) return;
        last = now;
        const mass=Number(node.widgets?.find(w=>w.name==="reference_mass")?.value ?? 1), shown=liveView(live);
        const redistribute=String(node.widgets?.find(w=>w.name==="reference_mode")?.value ?? "redistribute").startsWith("redistribute");
        find("mass").textContent=mass.toFixed(2);
        const at=massPosition(redistribute ? mass : 1), side=at<49.5 ? -1 : at>50.5 ? 1 : 0;
        const fill=find("mass-fill"), tint=side<0 ? "#ffb35c" : "#4fe3ce";
        fill.style.left=`${Math.min(50,at)}%`; fill.style.width=`${Math.abs(at-50)}%`; fill.style.background=tint;
        fill.style.textAlign=side<0 ? "right" : "left"; fill.style.direction=side<0 ? "rtl" : "ltr";
        const arrows=side ? "›".repeat(40) : ""; if (fill.textContent!==arrows) fill.textContent=arrows;
        find("mass-left").style.color=side<0 ? tint : "#7186b5"; find("mass-right").style.color=side>0 ? tint : "#7186b5";
        find("mass-word").style.color=side ? tint : "#dce6ff";
        find("mass-word").textContent=!redistribute ? "Guide influence: automatic" : mass<.98 ? "Pulling toward your prompt" : mass>1.02 ? "Pulling toward the guide" : "Balanced";
        find("mass-text").textContent=!redistribute ? "reference_mass only works in redistribute mode" : !shown.ready ? ""
          : Math.abs(mass-1)<=.02 ? `The guide gets ${Math.round(100*shown.share)}% of the attention` : `The guide gets ${Math.round(100*guideShare(shown.share,mass))}% of the attention (normal: ${Math.round(100*shown.share)}%)`;
        const view=shown, still=window.matchMedia?.("(prefers-reduced-motion: reduce)").matches, H=74, dpr=window.devicePixelRatio || 1;
        for (const [name, key, color] of lanes) {
          const canvas=find(name+"-lines"), ctx=canvas.getContext("2d"), W=canvas.clientWidth || 160;
          if (canvas.width !== Math.round(W*dpr) || canvas.height !== H*dpr) { canvas.width=Math.round(W*dpr); canvas.height=H*dpr; }
          ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,W,H);
          const step=Math.max(1,Math.round(view.lines.length/24));
          const lines=view.ready ? view.lines.filter((_,i)=>i%step===0).map(l=>[l[key],l.x]) : Array.from({length:18},(_,i)=>[(i+.5)/18,(i+.5)/18]);
          ctx.lineCap="round"; ctx.lineWidth=1.5; ctx.strokeStyle=color; ctx.fillStyle="#fff";
          const t=(now/1500)%1, u=1-t, y=u*u*u*3+3*u*u*t*H*.5+3*u*t*t*H*.5+t*t*t*(H-3);
          for (const [from,to] of lines) {
            ctx.globalAlpha=view.ready ? .8 : .15;
            ctx.beginPath(); ctx.moveTo(from*W,3); ctx.bezierCurveTo(from*W,H*.5,to*W,H*.5,to*W,H-3); ctx.stroke();
            if (view.ready && running && !still) {
              ctx.globalAlpha=Math.sin(Math.PI*t); ctx.beginPath();
              ctx.arc(((u*u*u+3*u*u*t)*from+(3*u*t*t+t*t*t)*to)*W,y,1.6,0,Math.PI*2); ctx.fill();
            }
          }
          ctx.globalAlpha=1;
        }
      }
      let running=false;
      function showLive() {
        const view=liveView(live);
        if (!view.ready) return;
        find("after").textContent=`${view.after}%`; find("before").textContent=`${view.before}%`;
        const gain=view.after-view.before;
        find("message").textContent=gain>=5 ? `In time with the guide: ${view.before}% → ${view.after}%` : view.after>=80
          ? "This guide is already easy to follow" : "Weak sync: raise strength or reference_mass";
        for (const bar of host.querySelectorAll(".done")) bar.style.width=`${100*(live.active[1]+1)/live.total}%`;
        if (live.steps) {
          find("step").textContent=running ? `Step ${live.step} of ${live.steps}` : "✓ Finished";
          find("progress").style.width=`${100*(live.step-1+(live.active[1]+1)/live.total)/live.steps}%`;
        }
      }
      const panel={update(data){
        if(data.phase === "kernels") return renderKernels(kernelBody, kernelInfo, data);
        if(data.phase === "blocks") { addBlocks(blocks, data); if (showBlocks) renderBlocks(blocksBody, blocksInfo, blocks); return; }
        if(data.phase === "metrics") return updateMetrics(data);
        if(data.phase === "guide") {
          live.moments={}; live.windows={}; running=true;
          for (const strip of host.querySelectorAll(".guide")) strip.replaceChildren(...data.thumbnails.filter((_,i)=>i%2===0)
            .map(src=>Object.assign(document.createElement("img"),{src,style:"flex:1 1 0;min-width:0;height:100%;object-fit:cover"})));
          return;
        }
        if(data.phase !== "live") return;
        addLive(live,data);
        running=!(live.steps && live.step===live.steps && live.active[1]===live.total-1);
        showLive();
      }};
      panels.set(String(node.id),panel);
      // IDs can change when restoring/copying a workflow.
      const added=node.onAdded;
      node.onAdded=function(){ const r=added?.apply(this,arguments); for(const [id,p] of panels) if(p===panel) panels.delete(id); panels.set(String(node.id),panel); return r; };
      node.properties ??= {};
      const toggle=node.addWidget("toggle", "Show TARA preview", true, value => setVisible(value),
                                  {serialize:false});
      const metricsToggle=node.addWidget("toggle", "Show inference metrics", false, value => setMetrics(value),
                                         {serialize:false});
      const blocksToggle=node.addWidget("toggle", "Show block activity", false, value => setBlocks(value),
                                        {serialize:false});
      const kernelWidget=node.addDOMWidget("tara_kernel_speed","div",kernelHost,
          {serialize:false,hideOnZoom:false,getMinHeight:()=>visible ? 184 : 0,getMaxHeight:()=>visible ? 184 : 0});
      const kernelComputeSize=kernelWidget.computeSize;
      kernelWidget.computeSize=function(...args){
        return visible ? (kernelComputeSize?.apply(this,args) ?? [390,184]) : [0,-4];
      };
      const metricsWidget=node.addDOMWidget("tara_inference_metrics","div",metricsHost,
          {serialize:false,hideOnZoom:false,getMinHeight:()=>showMetrics ? 236 : 0,getMaxHeight:()=>showMetrics ? 236 : 0});
      const metricsComputeSize=metricsWidget.computeSize;
      metricsWidget.computeSize=function(...args){
        return showMetrics ? (metricsComputeSize?.apply(this,args) ?? [390,236]) : [0,-4];
      };
      const blocksWidget=node.addDOMWidget("tara_block_activity","div",blocksHost,
          {serialize:false,hideOnZoom:false,getMinHeight:()=>showBlocks ? 206 : 0,getMaxHeight:()=>showBlocks ? 206 : 0});
      const blocksComputeSize=blocksWidget.computeSize;
      blocksWidget.computeSize=function(...args){
        return showBlocks ? (blocksComputeSize?.apply(this,args) ?? [390,206]) : [0,-4];
      };
      const monitor=node.addDOMWidget("tara_policy_monitor","div",host,
          {serialize:false,hideOnZoom:false,getMinHeight:()=>visible ? 408 : 0,
           getMaxHeight:()=>visible ? 408 : 0});
      const originalComputeSize=monitor.computeSize;
      monitor.computeSize=function(...args){
        return visible ? (originalComputeSize?.apply(this,args) ?? [390,408]) : [0,-4];
      };
      function setVisible(value, resize=true){
        visible=Boolean(value);
        node.properties.bfs_tara_preview=visible;
        toggle.value=visible;
        host.style.display=visible ? "" : "none";
        monitor.hidden=!visible;
        kernelHost.style.display=visible ? "" : "none";
        kernelWidget.hidden=!visible;
        cancelAnimationFrame(raf);
        if(visible && !removed) raf=requestAnimationFrame(draw);
        if(resize) fit();
      }
      function setMetrics(value, resize=true){
        showMetrics=Boolean(value);
        node.properties.tara_inference_metrics=showMetrics;
        metricsToggle.value=showMetrics;
        metricsHost.style.display=showMetrics ? "" : "none";
        metricsWidget.hidden=!showMetrics;
        drawMetrics();
        if(resize) fit();
      }
      function setBlocks(value, resize=true){
        showBlocks=Boolean(value);
        node.properties.tara_block_activity=showBlocks;
        blocksToggle.value=showBlocks;
        blocksHost.style.display=showBlocks ? "" : "none";
        blocksWidget.hidden=!showBlocks;
        askBlocks();
        if(showBlocks && blocks.total) renderBlocks(blocksBody,blocksInfo,blocks);
        if(resize) fit();
      }
      function fit(){
        const size=node.computeSize();
        node.setSize([Math.max(node.size[0],390),size[1]]);
        node.setDirtyCanvas(true,true);
      }
      const configured=node.onConfigure;
      node.onConfigure=function(){
        const r=configured?.apply(this,arguments);
        // Workflows saved before v0.8 hold the preview switch in this position.
        const sparse=node.widgets?.find(w=>w.name==="sparse_attention");
        if(sparse && !["auto","use connected","off (dense)"].includes(sparse.value)) sparse.value="auto";
        for(const [id,p] of panels) if(p===panel) panels.delete(id);
        panels.set(String(node.id),panel);
        setMetrics(node.properties.tara_inference_metrics === true, false);
        setBlocks(node.properties.tara_block_activity === true, false);
        setVisible(node.properties.bfs_tara_preview !== false);
        return r;
      };
      node.setSize([Math.max(node.size[0],390),Math.max(node.size[1],880)]);
      const remove=node.onRemoved;
      node.onRemoved=function(){ removed=true;cancelAnimationFrame(raf);clearInterval(clock);api.removeEventListener("execution_start",askBlocks);for(const [id,p] of panels) if(p===panel) panels.delete(id);return remove?.apply(this,arguments); };
      setMetrics(node.properties.tara_inference_metrics === true, false);
      setBlocks(node.properties.tara_block_activity === true, false);
      setVisible(node.properties.bfs_tara_preview !== false, false);
      return result;
    };
  }
});
