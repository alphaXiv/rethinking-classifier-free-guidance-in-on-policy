#!/usr/bin/env node
"use strict";

const fs = require("fs");
const path = require("path");
const data = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "results", "summary.json"), "utf8"));
const outDir = path.join(__dirname, "..", "reports", "cfg-opd", "images");
fs.mkdirSync(outDir, { recursive: true });

const W = 900, H = 520;
const C = { ink: "#172033", muted: "#64748b", grid: "#dce3ed", naive: "#d95f59", pdm: "#2563a6", ibm: "#7c5aa6", positive: "#d39a28", good: "#278866", bg: "#fbfcfe" };
const esc = s => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;");
function text(x, y, s, opts = "") { return `<text x="${x}" y="${y}" ${opts}>${esc(s)}</text>`; }
function base(title, subtitle) {
  return [`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">`,
    `<rect width="100%" height="100%" fill="${C.bg}"/>`,
    `<style>text{font-family:Inter,ui-sans-serif,system-ui,-apple-system,sans-serif;fill:${C.ink}}.title{font-size:24px;font-weight:700}.sub{font-size:14px;fill:${C.muted}}.axis{font-size:13px;fill:${C.muted}}.label{font-size:14px;font-weight:600}.value{font-size:14px;font-weight:700}</style>`,
    text(56, 44, title, `class="title"`), text(56, 68, subtitle, `class="sub"`)];
}
function save(name, parts) { parts.push("</svg>"); fs.writeFileSync(path.join(outDir, name), parts.join("\n") + "\n"); }
function axes(parts, x0, y0, x1, y1, yMax, ticks, yLabel) {
  for (const t of ticks) {
    const y = y1 - (t / yMax) * (y1 - y0);
    parts.push(`<line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" stroke="${C.grid}" stroke-width="1"/>`);
    parts.push(text(x0 - 10, y + 5, t.toFixed(4), `class="axis" text-anchor="end"`));
  }
  parts.push(`<line x1="${x0}" y1="${y0}" x2="${x0}" y2="${y1}" stroke="${C.ink}"/>`);
  parts.push(`<line x1="${x0}" y1="${y1}" x2="${x1}" y2="${y1}" stroke="${C.ink}"/>`);
  parts.push(text(18, (y0 + y1) / 2, yLabel, `class="axis" text-anchor="middle" transform="rotate(-90 18 ${(y0 + y1) / 2})"`));
}
function legend(parts, items, x = 570, y = 42) {
  items.forEach((it, i) => {
    const xx = x + i * 115;
    parts.push(`<line x1="${xx}" y1="${y}" x2="${xx + 23}" y2="${y}" stroke="${it[1]}" stroke-width="4"/>`);
    parts.push(text(xx + 30, y + 5, it[0], `class="axis"`));
  });
}

// Figure 1: primary excess degradation.
{
  const parts = base("PDM reduced excess error after a guidance-scale shift", "Held-out guided NMSE increase from γ = 2.0 (training scale) to γ = 2.5; mean over 8 paired seeds");
  const vals = [data.headline.naive_excess_gamma_2_to_2_5, data.headline.pdm_excess_gamma_2_to_2_5];
  const labels = ["Naive composed", "PDM"];
  const colors = [C.naive, C.pdm];
  const x = [265, 545], yTop = 120, yBase = 410, max = 0.00072;
  [0, .0002, .0004, .0006].forEach(t => {
    const y = yBase - (t / max) * (yBase - yTop);
    parts.push(`<line x1="130" y1="${y}" x2="790" y2="${y}" stroke="${C.grid}"/>`);
    parts.push(text(120, y + 5, t.toFixed(4), `class="axis" text-anchor="end"`));
  });
  vals.forEach((v, i) => {
    const h = (v / max) * (yBase - yTop), yy = yBase - h;
    parts.push(`<rect x="${x[i]}" y="${yy}" width="120" height="${h}" rx="7" fill="${colors[i]}"/>`);
    parts.push(text(x[i] + 60, yy - 12, v.toFixed(6), `class="value" text-anchor="middle"`));
    parts.push(text(x[i] + 60, yBase + 28, labels[i], `class="label" text-anchor="middle"`));
  });
  parts.push(`<rect x="604" y="110" width="202" height="72" rx="12" fill="#e7f5ef" stroke="#a6d7c5"/>`);
  parts.push(text(705, 141, "20.0% less excess", `class="value" text-anchor="middle" fill="${C.good}"`));
  parts.push(text(705, 164, "7 of 8 paired seeds won", `class="sub" text-anchor="middle"`));
  parts.push(text(28, 275, "Excess guided NMSE", `class="axis" text-anchor="middle" transform="rotate(-90 28 275)"`));
  save("headline_excess.svg", parts);
}

// Figure 2: guidance sweep.
{
  const parts = base("Robustness across inference guidance scales", "Lower is better; means over 8 paired seeds and 24 held-out style–prompt evaluations per seed");
  const gammas = [1, 1.5, 2, 2.5], x0 = 115, x1 = 835, y0 = 105, y1 = 420, yMax = 0.0037;
  axes(parts, x0, y0, x1, y1, yMax, [0, .001, .002, .003], "Guided NMSE");
  const series = [["Naive", data.objectives.naive.guided_nmse, C.naive], ["PDM", data.objectives.pdm.guided_nmse, C.pdm],
    ["Independent", data.objectives.independent_branch_matching.guided_nmse, C.ibm], ["Positive only", data.objectives.positive_only.guided_nmse, C.positive]];
  const sx = g => x0 + ((g - 1) / 1.5) * (x1 - x0), sy = v => y1 - (v / yMax) * (y1 - y0);
  gammas.forEach(g => { parts.push(text(sx(g), y1 + 27, g.toFixed(1), `class="axis" text-anchor="middle"`)); });
  series.forEach(([name, values, color]) => {
    const pts = gammas.map(g => `${sx(g)},${sy(values[String(g)])}`).join(" ");
    parts.push(`<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="3"/>`);
    gammas.forEach(g => parts.push(`<circle cx="${sx(g)}" cy="${sy(values[String(g)])}" r="5" fill="${color}" stroke="white" stroke-width="2"/>`));
  });
  legend(parts, [["Naive", C.naive], ["PDM", C.pdm], ["Independent", C.ibm], ["Positive", C.positive]], 355, 91);
  parts.push(text((x0 + x1) / 2, 482, "Inference guidance scale (training used γ = 2.0)", `class="axis" text-anchor="middle"`));
  save("guidance_sweep.svg", parts);
}

// Figure 3: mechanism dynamics.
{
  const parts = base("PDM kept the privileged negative branch closer to its teacher", "Training negative-branch NMSE; paired objectives share schedules, states, noises, and seeds");
  const steps = data.training_dynamics.steps, x0 = 100, x1 = 840, y0 = 105, y1 = 420, yMax = 0.0018;
  axes(parts, x0, y0, x1, y1, yMax, [0, .0005, .001, .0015], "Negative-branch NMSE");
  const sx = s => x0 + ((s - 1) / 319) * (x1 - x0), sy = v => y1 - (v / yMax) * (y1 - y0);
  [["Naive", data.training_dynamics.naive_negative_nmse, C.naive], ["PDM", data.training_dynamics.pdm_negative_nmse, C.pdm]].forEach(([name, vals, color]) => {
    parts.push(`<polyline points="${steps.map((s, i) => `${sx(s)},${sy(vals[i])}`).join(" ")}" fill="none" stroke="${color}" stroke-width="3"/>`);
    steps.forEach((s, i) => parts.push(`<circle cx="${sx(s)}" cy="${sy(vals[i])}" r="4" fill="${color}"/>`));
  });
  [1, 80, 160, 240, 320].forEach(s => parts.push(text(sx(s), y1 + 27, s, `class="axis" text-anchor="middle"`)));
  legend(parts, [["Naive", C.naive], ["PDM", C.pdm]], 625, 90);
  parts.push(text((x0 + x1) / 2, 482, "Optimization step", `class="axis" text-anchor="middle"`));
  save("negative_branch_dynamics.svg", parts);
}

// Figure 4: paired seed outcome.
{
  const parts = base("High-guidance improvement was consistent across paired seeds", "PDM percentage change versus naive guided NMSE at γ = 2.5; below zero favors PDM");
  const vals = data.paired_gamma_2_5_change_pct, x0 = 105, x1 = 840, y0 = 110, y1 = 420, min = -22, max = 6;
  const sx = i => x0 + (i / 7) * (x1 - x0), sy = v => y0 + ((max - v) / (max - min)) * (y1 - y0);
  [-20, -10, 0].forEach(t => {
    parts.push(`<line x1="${x0}" y1="${sy(t)}" x2="${x1}" y2="${sy(t)}" stroke="${t === 0 ? C.ink : C.grid}" stroke-width="${t === 0 ? 2 : 1}"/>`);
    parts.push(text(x0 - 12, sy(t) + 5, `${t}%`, `class="axis" text-anchor="end"`));
  });
  vals.forEach((d, i) => {
    parts.push(`<line x1="${sx(i)}" y1="${sy(0)}" x2="${sx(i)}" y2="${sy(d.change_pct)}" stroke="${d.change_pct < 0 ? C.good : C.naive}" stroke-width="6" stroke-linecap="round"/>`);
    parts.push(`<circle cx="${sx(i)}" cy="${sy(d.change_pct)}" r="7" fill="${d.change_pct < 0 ? C.good : C.naive}" stroke="white" stroke-width="2"/>`);
    parts.push(text(sx(i), y1 + 25, d.seed, `class="axis" text-anchor="middle"`));
  });
  parts.push(text((x0 + x1) / 2, 482, "Paired seed", `class="axis" text-anchor="middle"`));
  parts.push(text(25, 270, "PDM change vs naive", `class="axis" text-anchor="middle" transform="rotate(-90 25 270)"`));
  save("paired_seeds.svg", parts);
}

// Figure 5: objective control.
{
  const parts = base("Direction-aware matching beat simpler branch objectives", "Held-out guided NMSE at γ = 2.5; mean over 8 seeds, lower is better");
  const rows = [["PDM", data.objectives.pdm.guided_nmse["2.5"], C.pdm], ["Naive", data.objectives.naive.guided_nmse["2.5"], C.naive],
    ["Independent", data.objectives.independent_branch_matching.guided_nmse["2.5"], C.ibm], ["Positive only", data.objectives.positive_only.guided_nmse["2.5"], C.positive]];
  const x0 = 195, x1 = 825, max = .0038;
  rows.forEach((r, i) => {
    const y = 125 + i * 83, width = (r[1] / max) * (x1 - x0);
    parts.push(text(x0 - 18, y + 24, r[0], `class="label" text-anchor="end"`));
    parts.push(`<rect x="${x0}" y="${y}" width="${width}" height="38" rx="6" fill="${r[2]}"/>`);
    parts.push(text(x0 + width + 12, y + 26, r[1].toFixed(6), `class="value"`));
  });
  parts.push(text((x0 + x1) / 2, 482, "Guided NMSE", `class="axis" text-anchor="middle"`));
  save("objective_controls.svg", parts);
}

console.log(`Wrote 5 figures to ${outDir}`);
