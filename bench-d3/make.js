// bench-d3: scatterplots and dot plots drawn the way d3 draws them on a canvas, for the benchmark. d3's scales place
// everything and pick the ticks and their labels (d3-format: thousands separators, SI suffixes, "e" notation, the
// minus sign U+2212); d3-axis only draws SVG, so the axes are drawn here in its style (6 px ticks, 3 px padding,
// 10px sans-serif) or in the styles of Bostock's examples and Observable Plot (gridlines at 10% opacity, no domain
// line). Most figures keep their dots off the axis lines (an inset domain, or data that stops short of the niced
// ends): a dot on the y axis line hides its ticks below it from Dot Scraper's axis detection, which `basic` and `sci`
// keep as the finding. Each figure also writes a CSV of its dots in data units with the tick values in header lines, as bench-r2's
// (tools/truth-csv.mjs), and the dots' exact pixel positions for make.mjs to check the truth against the ticks
// Dot Scraper detects.
//
// One pixel convention throughout, so that a tick is exactly where its value's dots are: on a 1x canvas the range
// ends and ticks sit on pixel centers (a 1 px line is crisp there), on a 2x canvas on whole CSS pixels (a 1 CSS px
// line is 2 px wide and crisp there). Each scale's length is a whole number of px per tick interval (per decade on a
// log scale, per two lanes' spacing on a category axis), so every tick lands on such a place.
//
// Opened by make.mjs in headless Chrome (npm run serve first); opened in a browser, it shows the figures.

import { createRng } from '../src/core/rng.js';

const d3 = window.d3;

const WIDTH = 640; // CSS px, a figure's default width
const HEIGHT = 420; // CSS px
const MARGIN = { top: 20, right: 24, bottom: 40, left: 56 }; // CSS px
const TICK = 6; // CSS px, d3-axis's tick length
const TICK_PAD = 3; // CSS px, d3-axis's padding between a tick and its label
const FONT = '10px sans-serif'; // d3-axis's
const PLOT_FONT = '10px system-ui, sans-serif'; // Observable Plot's
const GRID = 'rgba(0, 0, 0, 0.1)'; // Bostock's and Plot's gridlines: currentColor at 10% opacity
const SIG = 10; // significant digits of the values written to the CSVs (positions come from the rounded values)
const LEGEND_ROW = 16; // CSS px between legend entries
const T95 = 1.96; // normal quantile for the 95% bands

const round = v => +v.toPrecision(SIG);
// a tick value as plain ASCII for the CSV header (no U+2212, no exponent for these ranges)
const plain = v => String(+v.toPrecision(12));

// one seeded stream per figure, from its name, so that editing one figure leaves the others' data alone
function rngFor(name) {
    let h = 2166136261;
    for (const c of name)
        h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
    return createRng(h);
}

// A d3 scale for one axis, its length (px), every tick drawn and the labeled ones with their labels, and the CSV
// header's scale line. spec: { type: 'linear', domain, ticks, format } (domain niced), { type: 'log', decades: [a, b],
// format } (ticks 1–9 times each power of ten, the powers labeled), or { type: 'lanes', names } (a point scale,
// lane k = 1, 2, … at the center of its band).
function axisScale(spec, target) {
    if (spec.type === 'log') {
        const [a, b] = spec.decades;
        const scale = d3.scaleLog().domain([10 ** a, 10 ** b]);
        const length = (b - a) * Math.round(target / (b - a));
        const ticks = scale.ticks();
        const fmt = d3.format(spec.format ?? ',');
        const labeled = ticks.filter(v => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9);
        return { scale, length, ticks, labeled, label: fmt, header: `log, min=${plain(10 ** a)}, max=${plain(10 ** b)}` };
    }
    if (spec.type === 'lanes') {
        const n = spec.names.length;
        const length = 2 * n * Math.round(target / (2 * n));
        const ticks = d3.range(1, n + 1);
        const scale = d3.scalePoint().domain(ticks).padding(0.5);
        return { scale, length, ticks, labeled: ticks, label: k => spec.names[k - 1], header: `linear, min=0.5, max=${n + 0.5}`, lanes: true };
    }
    const count = spec.ticks ?? Math.round(target / 60);
    // inset: the domain widened by this share of its span on each side before nicing, keeping dots off the axis lines
    const [d0, d1] = spec.domain;
    const pad = (spec.inset ?? 0) * (d1 - d0);
    const scale = d3.scaleLinear().domain([d0 - pad, d1 + pad]).nice(count);
    const ticks = scale.ticks(count);
    const [a, b] = scale.domain();
    const n = Math.round((b - a) / (ticks[1] - ticks[0]));
    if (ticks[0] !== a || ticks[ticks.length - 1] !== b || ticks.length !== n + 1)
        throw new Error(`the niced domain ${a}–${b} doesn't end on ticks ${ticks}`);
    const length = n * Math.round(target / n);
    const label = typeof spec.format === 'function' ? spec.format : scale.tickFormat(count, spec.format);
    return { scale, length, ticks, labeled: ticks, label, header: `linear, min=${plain(a)}, max=${plain(b)}` };
}

/**
 * A figure: a canvas sized for its axes, and what's drawn on it collected for the CSV.
 *
 * @param {{name: string, dpr?: number, width?: number, height?: number, margin?: object, x: object, y: object}} spec
 *   CSS px
 */
function figure(spec) {
    const dpr = spec.dpr ?? 1;
    const margin = { ...MARGIN, ...spec.margin };
    const o = dpr === 1 ? 0.5 : 0;
    const xa = axisScale(spec.x, (spec.width ?? WIDTH) - margin.left - margin.right);
    const ya = axisScale(spec.y, (spec.height ?? HEIGHT) - margin.top - margin.bottom);
    const width = margin.left + xa.length + margin.right;
    const height = margin.top + ya.length + margin.bottom;
    const left = margin.left + o;
    const right = left + xa.length;
    const top = margin.top + o;
    const bottom = top + ya.length;
    xa.scale.range([left, right]);
    ya.scale.range([bottom, top]);
    const canvas = document.createElement('canvas');
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, width, height);
    return {
        name: spec.name, dpr, canvas, ctx, xa, ya, left, right, top, bottom, width, height, margin,
        x: v => xa.scale(v), y: v => ya.scale(v), rows: [], px: [], groups: false,
    };
}

// gridlines at the ticks across the plot, under everything else
function grid(fig, { x = true, y = true, color = GRID } = {}) {
    const { ctx } = fig;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (x) {
        for (const t of fig.xa.ticks) {
            ctx.moveTo(fig.x(t), fig.bottom);
            ctx.lineTo(fig.x(t), fig.top);
        }
    }
    if (y) {
        for (const t of fig.ya.ticks) {
            ctx.moveTo(fig.left, fig.y(t));
            ctx.lineTo(fig.right, fig.y(t));
        }
    }
    ctx.stroke();
    ctx.restore();
}

// The bottom and left axes as d3-axis draws them: ticks, labels and (domain: true) the domain line with its outer
// ticks at the ends. rotate: the x labels turned by that many degrees, anchored at their ends. Titles: Observable's
// "→" at the x axis's right end and "↑" above the y axis, or yTitleTurned along it.
function axes(fig, { domain = true, color = '#000', font = FONT, rotate = 0, xTitle, yTitle, yTitleTurned } = {}) {
    const { ctx, xa, ya } = fig;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1;
    ctx.font = font;
    ctx.beginPath();
    for (const t of xa.ticks) {
        ctx.moveTo(fig.x(t), fig.bottom);
        ctx.lineTo(fig.x(t), fig.bottom + TICK);
    }
    for (const t of ya.ticks) {
        ctx.moveTo(fig.left, fig.y(t));
        ctx.lineTo(fig.left - TICK, fig.y(t));
    }
    if (domain) {
        ctx.moveTo(fig.left, fig.bottom + TICK);
        ctx.lineTo(fig.left, fig.bottom);
        ctx.lineTo(fig.right, fig.bottom);
        ctx.lineTo(fig.right, fig.bottom + TICK);
        ctx.moveTo(fig.left - TICK, fig.bottom);
        ctx.lineTo(fig.left, fig.bottom);
        ctx.lineTo(fig.left, fig.top);
        ctx.lineTo(fig.left - TICK, fig.top);
    }
    ctx.stroke();
    for (const t of xa.labeled) {
        const at = fig.bottom + TICK + TICK_PAD;
        if (rotate) {
            ctx.save();
            ctx.translate(fig.x(t), at);
            ctx.rotate(rotate * Math.PI / 180);
            ctx.textAlign = 'end';
            ctx.textBaseline = 'middle';
            // d3's examples shift turned labels by dx −0.8em, dy 0.15em, clear of their ticks
            ctx.fillText(xa.label(t), -8, 1.5);
            ctx.restore();
        }
        else {
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';
            ctx.fillText(xa.label(t), fig.x(t), at);
        }
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const t of ya.labeled)
        ctx.fillText(ya.label(t), fig.left - TICK - TICK_PAD, fig.y(t));
    if (xTitle) {
        ctx.textAlign = 'right';
        ctx.textBaseline = 'bottom';
        ctx.fillText(`${xTitle} →`, fig.right, fig.height - 4);
    }
    if (yTitle) {
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(`↑ ${yTitle}`, 4, fig.top - 12);
    }
    if (yTitleTurned) {
        ctx.save();
        ctx.translate(14, (fig.top + fig.bottom) / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(yTitleTurned, 0, 0);
        ctx.restore();
    }
    ctx.restore();
}

function circle(ctx, cx, cy, style, color) {
    ctx.beginPath();
    ctx.arc(cx, cy, style.r, 0, 2 * Math.PI);
    if (style.fill !== false) {
        ctx.globalAlpha = style.fillAlpha ?? style.alpha ?? 1;
        ctx.fillStyle = color;
        ctx.fill();
    }
    if (style.stroke) {
        ctx.globalAlpha = style.strokeAlpha ?? style.alpha ?? 1;
        ctx.strokeStyle = typeof style.stroke === 'function' ? style.stroke(color) : style.stroke;
        ctx.lineWidth = style.strokeWidth ?? 1;
        ctx.stroke();
    }
    ctx.globalAlpha = 1;
}

// Dots {x, y, group?, dx?} in data units (x a lane's number on a lane axis, dx the layout's offset from its center in
// CSS px), drawn in order, each recorded for the CSV. style: r (CSS px), color (or a function of the group), alpha,
// fillAlpha, stroke (a color or a function of the fill), strokeWidth, strokeAlpha, fill: false for rings.
function dots(fig, list, style) {
    const color = typeof style.color === 'function' ? style.color : () => style.color;
    for (const d of list) {
        const x = fig.xa.lanes ? d.x : round(d.x);
        const y = round(d.y);
        const cx = fig.x(x) + (d.dx ?? 0);
        const cy = fig.y(y);
        circle(fig.ctx, cx, cy, style, color(d.group));
        fig.rows.push([x, y, d.group]);
        if (d.group !== undefined)
            fig.groups = true;
        // the pixel position truthPixelsByTicks should give: on a lane axis x is the lane's center
        fig.px.push([fig.dpr * fig.x(x), fig.dpr * cy]);
    }
}

// a legend of swatches drawn in the dots' style with their labels, from (x, y), CSS px
function legend(fig, entries, x, y, style, font = FONT) {
    const { ctx } = fig;
    entries.forEach((e, i) => {
        circle(ctx, x + style.r, y + i * LEGEND_ROW, style, e.color);
        ctx.fillStyle = '#000';
        ctx.font = font;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(e.label, x + 2 * style.r + 6, y + i * LEGEND_ROW);
    });
}

function text(fig, s, x, y, { font = FONT, color = '#000', align = 'left', baseline = 'middle' } = {}) {
    const { ctx } = fig;
    ctx.font = font;
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = baseline;
    ctx.fillText(s, x, y);
}

// draw(ctx) clipped to the plot area
function clipped(fig, draw) {
    const { ctx } = fig;
    ctx.save();
    ctx.beginPath();
    ctx.rect(fig.left, fig.top, fig.right - fig.left, fig.bottom - fig.top);
    ctx.clip();
    draw(ctx);
    ctx.restore();
}

// a curve through (x, y) points in data units
function line(fig, points, { color = '#000', width = 1.5, dash = [] } = {}) {
    clipped(fig, ctx => {
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.setLineDash(dash);
        ctx.beginPath();
        points.forEach(([x, y], i) => (i ? ctx.lineTo(fig.x(x), fig.y(y)) : ctx.moveTo(fig.x(x), fig.y(y))));
        ctx.stroke();
    });
}

// a band between lower and upper curves [x, lo, hi] in data units, filled like d3.area
function band(fig, points, { color, alpha }) {
    clipped(fig, ctx => {
        ctx.globalAlpha = alpha;
        ctx.fillStyle = color;
        ctx.beginPath();
        points.forEach(([x, lo], i) => (i ? ctx.lineTo(fig.x(x), fig.y(lo)) : ctx.moveTo(fig.x(x), fig.y(lo))));
        for (const [x, , hi] of [...points].reverse())
            ctx.lineTo(fig.x(x), fig.y(hi));
        ctx.closePath();
        ctx.fill();
    });
}

// the figure's PNG, CSV and exact dot positions (image px)
function finish(fig) {
    const header = [
        `# x ticks: ${fig.xa.labeled.map(plain).join(', ')}`,
        `# y ticks: ${fig.ya.labeled.map(plain).join(', ')}`,
        `# x scale: ${fig.xa.header}`,
        `# y scale: ${fig.ya.header}`,
        // truthPixels' convention: the edge pixels' centers at the scales' min and max (half px on a 2x canvas)
        `# plot area: left=${fig.dpr * fig.left - 0.5}, top=${fig.dpr * fig.top - 0.5}, width=${fig.dpr * (fig.right - fig.left) + 1}, height=${fig.dpr * (fig.bottom - fig.top) + 1}`,
        '# source: drawn by bench-d3/make.js',
        fig.groups ? 'x,y,group' : 'x,y',
    ];
    const rows = fig.rows.map(([x, y, g]) => (fig.groups ? `${x},${y},${g}` : `${x},${y}`));
    return { name: fig.name, dpr: fig.dpr, png: fig.canvas.toDataURL('image/png'), csv: [...header, ...rows].join('\n') + '\n', px: fig.px, lanes: !!fig.xa.lanes };
}

// --- data ---

function linearData(rng, n, { x0 = 0, x1 = 100, a = 20, b = 0.6, sd = 8 } = {}) {
    return d3.range(n).map(() => {
        const x = x0 + (x1 - x0) * rng.uniform();
        return { x, y: a + b * x + sd * rng.normal() };
    });
}

function cluster(rng, n, mx, my, sx, sy, group) {
    return d3.range(n).map(() => ({ x: mx + sx * rng.normal(), y: my + sy * rng.normal(), group }));
}

const extent = (list, key) => d3.extent(list, d => d[key]);

// ordinary least squares of y on x, with the 95% band of the mean
function ols(list) {
    const n = list.length;
    const xbar = d3.mean(list, d => d.x);
    const ybar = d3.mean(list, d => d.y);
    const sxx = d3.sum(list, d => (d.x - xbar) ** 2);
    const b = d3.sum(list, d => (d.x - xbar) * (d.y - ybar)) / sxx;
    const a = ybar - b * xbar;
    const s = Math.sqrt(d3.sum(list, d => (d.y - a - b * d.x) ** 2) / (n - 2));
    return {
        at: x => a + b * x,
        band: xs => xs.map(x => {
            const h = T95 * s * Math.sqrt(1 / n + (x - xbar) ** 2 / sxx);
            return [x, a + b * x - h, a + b * x + h];
        }),
    };
}

// a Gaussian kernel smoother of y on x with bandwidth h, and its approximate 95% band
function smooth(list, xs, h) {
    const fit = x => {
        const w = list.map(d => Math.exp(-0.5 * ((x - d.x) / h) ** 2));
        const sw = d3.sum(w);
        return { m: d3.sum(list, (d, i) => w[i] * d.y) / sw, w, sw };
    };
    const s = Math.sqrt(d3.mean(list, d => (d.y - fit(d.x).m) ** 2));
    return xs.map(x => {
        const { m, w, sw } = fit(x);
        const se = s * Math.sqrt(d3.sum(w, v => v * v)) / sw;
        return [x, m - T95 * se, m + T95 * se, m];
    });
}

// A beeswarm: x offsets (CSS px) for dots at ys (CSS px) so that none overlap, each placed in order of y at the
// offset nearest the lane's center that clears the dots already placed. O(n²).
function swarm(ys, r, gap = 0.5) {
    const d = 2 * r + gap;
    const order = d3.range(ys.length).sort((i, j) => ys[i] - ys[j]);
    const dx = new Array(ys.length);
    const placed = [];
    for (const i of order) {
        const near = placed.filter(j => Math.abs(ys[j] - ys[i]) < d);
        const candidates = [0];
        for (const j of near) {
            const h = Math.sqrt(d * d - (ys[j] - ys[i]) ** 2);
            candidates.push(dx[j] - h, dx[j] + h);
        }
        const clear = c => near.every(j => (c - dx[j]) ** 2 + (ys[i] - ys[j]) ** 2 >= d * d - 1e-6);
        dx[i] = candidates.filter(clear).sort((a, b) => Math.abs(a) - Math.abs(b) || a - b)[0];
        placed.push(i);
    }
    return dx;
}

const darker = c => d3.color(c).darker(1).formatHex();
const TAB = d3.schemeTableau10;
const CAT = d3.schemeCategory10;
const groupColor = (palette, names) => g => palette[names.indexOf(g)];

// --- the figures ---

const FIGURES = [];
const add = (name, draw) => FIGURES.push({ name, draw });

add('basic', name => {
    const rng = rngFor(name);
    const data = linearData(rng, 120);
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 3.5, color: 'steelblue' });
    return fig;
});

add('hollow', name => {
    // Bostock's scatterplot: rings, gridlines at 10%, no domain line, titles at the ends
    const rng = rngFor(name);
    const data = linearData(rng, 150, { x0: 10, x1: 45, a: 5, b: 0.8, sd: 4 });
    const fig = figure({ name, margin: { top: 28 }, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    grid(fig);
    axes(fig, { domain: false, xTitle: 'Miles per gallon', yTitle: 'Horsepower (×10)' });
    dots(fig, data, { r: 3.5, color: 'steelblue', fill: false, stroke: 'steelblue', strokeWidth: 1.5 });
    return fig;
});

add('alpha-light', name => {
    const rng = rngFor(name);
    const data = linearData(rng, 250, { x0: 4, x1: 96, sd: 10 });
    const fig = figure({ name, dpr: 2, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 4, color: TAB[0], alpha: 0.6 });
    return fig;
});

add('alpha-heavy', name => {
    const rng = rngFor(name);
    const data = [...cluster(rng, 500, 40, 45, 9, 7), ...cluster(rng, 300, 65, 30, 6, 5)];
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 4, color: TAB[0], alpha: 0.25 });
    return fig;
});

add('dense', name => {
    const rng = rngFor(name);
    const data = d3.range(2500).map(() => {
        const x = rng.normal();
        return { x, y: 0.6 * x + 0.8 * rng.normal() };
    });
    const fig = figure({ name, dpr: 2, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    grid(fig);
    axes(fig, { domain: false, font: PLOT_FONT });
    dots(fig, data, { r: 1.8, color: '#000', alpha: 0.15 });
    return fig;
});

add('tiny', name => {
    const rng = rngFor(name);
    const data = cluster(rng, 600, 50, 50, 15, 15);
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 1.5, color: '#333' });
    return fig;
});

// tiny's points (its seed) with dots of radius 2.5, to tell the size Dot Scraper stops finding them at
add('tiny2', name => {
    const rng = rngFor('tiny');
    const data = cluster(rng, 600, 50, 50, 15, 15);
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 2.5, color: '#333' });
    return fig;
});

add('large', name => {
    const rng = rngFor(name);
    const data = linearData(rng, 60, { sd: 12 });
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    grid(fig);
    axes(fig, { domain: false, font: PLOT_FONT });
    dots(fig, data, { r: 8, color: TAB[1], alpha: 0.7 });
    return fig;
});

add('groups3', name => {
    const rng = rngFor(name);
    const names = ['setosa', 'versicolor', 'virginica'];
    const data = names.flatMap((g, i) => cluster(rng, 50, 4.5 + 1.2 * i, 2.5 + 1.6 * i, 0.45, 0.4, g));
    const fig = figure({ name, x: { domain: extent(data, 'x'), inset: 0.04 }, y: { domain: extent(data, 'y') } });
    axes(fig, { xTitle: 'Sepal length (cm)' });
    const color = groupColor(CAT, names);
    dots(fig, data, { r: 3.5, color });
    legend(fig, names.map(g => ({ label: g, color: color(g) })), fig.left + 12, fig.top + 10, { r: 3.5 });
    return fig;
});

add('groups6', name => {
    const rng = rngFor(name);
    const names = ['Africa', 'Americas', 'Asia', 'Europe', 'Oceania', 'Other'];
    const data = names.flatMap((g, i) => cluster(rng, 40, 20 + 12 * i, 30 + 25 * rng.uniform() + 6 * i, 6, 8, g));
    const fig = figure({ name, dpr: 2, margin: { right: 96 }, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    const color = groupColor(TAB, names);
    dots(fig, data, { r: 3, color });
    legend(fig, names.map(g => ({ label: g, color: color(g) })), fig.right + 16, fig.top + 10, { r: 3 });
    return fig;
});

add('groups-alpha', name => {
    const rng = rngFor(name);
    const names = ['A', 'B', 'C'];
    const data = names.flatMap((g, i) => cluster(rng, 150, 35 + 15 * i, 30 + 8 * i, 10, 8, g));
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    const color = groupColor(d3.schemeSet1, names);
    dots(fig, data, { r: 4.5, color, alpha: 0.5 });
    legend(fig, names.map(g => ({ label: g, color: color(g) })), fig.right - 40, fig.top + 10, { r: 4.5, alpha: 0.5 });
    return fig;
});

add('stroke-darker', name => {
    const rng = rngFor(name);
    const names = ['treated', 'control'];
    const data = names.flatMap((g, i) => linearData(rng, 60, { x0: 4, x1: 96, a: 15 + 20 * i, b: 0.5, sd: 7 }).map(d => ({ ...d, group: g })));
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    const color = groupColor(d3.schemeSet2, names);
    dots(fig, data, { r: 4.5, color, stroke: darker });
    legend(fig, names.map(g => ({ label: g, color: color(g) })), fig.left + 12, fig.top + 10, { r: 4.5, stroke: darker });
    return fig;
});

add('stroke-white', name => {
    const rng = rngFor(name);
    const data = linearData(rng, 220, { x0: 4, x1: 96, sd: 6 });
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 6, color: TAB[2], stroke: '#fff', strokeWidth: 1.5 });
    return fig;
});

add('fill-alpha-stroke', name => {
    const rng = rngFor(name);
    const names = ['north', 'south', 'east'];
    const data = names.flatMap((g, i) => cluster(rng, 50, 30 + 18 * i, 60 - 12 * i, 9, 9, g));
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    const color = groupColor(d3.schemeDark2, names);
    const style = { r: 5, color, fillAlpha: 0.3, stroke: c => c, strokeWidth: 1 };
    dots(fig, data, style);
    legend(fig, names.map(g => ({ label: g, color: color(g) })), fig.right - 50, fig.top + 10, style);
    return fig;
});

add('thousands', name => {
    const rng = rngFor(name);
    const data = d3.range(150).map(() => {
        const x = 2000 + 55000 * rng.uniform();
        return { x, y: 200 + 0.035 * x + 250 * rng.normal() };
    });
    const fig = figure({ name, margin: { top: 28 }, x: { domain: extent(data, 'x'), format: ',' }, y: { domain: extent(data, 'y'), format: ',' } });
    grid(fig);
    axes(fig, { domain: false, font: PLOT_FONT, xTitle: 'Income ($)', yTitle: 'Spending ($)' });
    dots(fig, data, { r: 3, color: TAB[0] });
    return fig;
});

add('decimals', name => {
    const rng = rngFor(name);
    const data = d3.range(140).map(() => {
        const x = 0.05 + 0.9 * rng.uniform();
        return { x, y: 0.4 * (x - 0.5) + 0.08 * rng.normal() };
    });
    const fig = figure({ name, x: { domain: [0, 1], format: '.1f' }, y: { domain: extent(data, 'y'), format: '.2f' } });
    axes(fig);
    dots(fig, data, { r: 3.5, color: CAT[3] });
    return fig;
});

add('si', name => {
    const rng = rngFor(name);
    const data = d3.range(160).map(() => {
        const x = 1.9e6 * rng.uniform();
        return { x, y: 3000 + 0.02 * x + 5000 * rng.normal() };
    });
    const fig = figure({ name, dpr: 2, x: { domain: extent(data, 'x'), format: '~s' }, y: { domain: extent(data, 'y'), format: '~s' } });
    axes(fig);
    dots(fig, data, { r: 3, color: CAT[1] });
    return fig;
});

add('sci', name => {
    const rng = rngFor(name);
    const data = d3.range(120).map(() => {
        const x = 100 * rng.uniform();
        return { x, y: Math.max(1e4, 4.5e4 * x + 4e5 * rng.normal()) };
    });
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: [0, d3.max(data, d => d.y)], ticks: 6, format: '~e' } });
    axes(fig, { yTitleTurned: 'Count' });
    dots(fig, data, { r: 3.5, color: CAT[4] });
    return fig;
});

add('log-x', name => {
    const rng = rngFor(name);
    const data = d3.range(150).map(() => {
        const lx = 0.2 + 4.6 * rng.uniform();
        return { x: 10 ** lx, y: 10 + 12 * lx + 6 * rng.normal() };
    });
    const fig = figure({ name, x: { type: 'log', decades: [0, 5] }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 3.5, color: 'steelblue', alpha: 0.7 });
    return fig;
});

add('log-log', name => {
    const rng = rngFor(name);
    const data = d3.range(200).map(() => {
        const lx = -1.8 + 3.6 * rng.uniform();
        return { x: 10 ** lx, y: 10 ** (3 + 1.2 * lx + 0.35 * rng.normal()) };
    });
    const fig = figure({ name, dpr: 2, x: { type: 'log', decades: [-2, 2], format: '~g' }, y: { type: 'log', decades: [0, 6], format: '~s' } });
    grid(fig);
    axes(fig, { domain: false, font: PLOT_FONT });
    dots(fig, data, { r: 3, color: TAB[4], alpha: 0.6 });
    return fig;
});

add('rotated', name => {
    const rng = rngFor(name);
    const data = d3.range(130).map(() => {
        const x = 1.21e6 + 7.6e5 * rng.uniform();
        return { x, y: 40 + 3e-5 * (x - 1.2e6) + 5 * rng.normal() };
    });
    const fig = figure({ name, margin: { bottom: 70 }, x: { domain: extent(data, 'x'), ticks: 10, format: ',d' }, y: { domain: extent(data, 'y') } });
    axes(fig, { rotate: -45 });
    dots(fig, data, { r: 3.5, color: CAT[0] });
    return fig;
});

add('lm-line', name => {
    const rng = rngFor(name);
    const data = linearData(rng, 90, { sd: 7 });
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    dots(fig, data, { r: 3.5, color: TAB[0] });
    const fit = ols(data);
    const [x0, x1] = fig.xa.scale.domain();
    line(fig, [[x0, fit.at(x0)], [x1, fit.at(x1)]], { color: TAB[2], width: 2 });
    return fig;
});

add('lm-band-under', name => {
    const rng = rngFor(name);
    const data = linearData(rng, 100, { x0: 4, x1: 96, sd: 9 });
    const fig = figure({ name, dpr: 2, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    const fit = ols(data);
    const xs = d3.ticks(...fig.xa.scale.domain(), 60);
    band(fig, fit.band(xs), { color: TAB[1], alpha: 0.2 });
    line(fig, xs.map(x => [x, fit.at(x)]), { color: TAB[1], width: 2 });
    dots(fig, data, { r: 3.5, color: TAB[1] });
    return fig;
});

add('lm-band-over', name => {
    const rng = rngFor(name);
    const names = ['2019', '2023'];
    const data = names.flatMap((g, i) => linearData(rng, 70, { x0: 4, x1: 96, a: 10 + 15 * i, b: 0.4 + 0.3 * i, sd: 8 }).map(d => ({ ...d, group: g })));
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    const color = groupColor(CAT, names);
    dots(fig, data, { r: 3.5, color, alpha: 0.8 });
    const xs = d3.ticks(...fig.xa.scale.domain(), 60);
    for (const g of names) {
        const fit = ols(data.filter(d => d.group === g));
        band(fig, fit.band(xs), { color: color(g), alpha: 0.15 });
        line(fig, xs.map(x => [x, fit.at(x)]), { color: color(g), width: 1.5 });
    }
    legend(fig, names.map(g => ({ label: g, color: color(g) })), fig.left + 12, fig.top + 10, { r: 3.5, alpha: 0.8 });
    return fig;
});

add('smooth', name => {
    const rng = rngFor(name);
    const data = d3.range(160).map(() => {
        const x = 10 * rng.uniform();
        return { x, y: Math.sin(x / 1.6) + 0.15 * x + 0.35 * rng.normal() };
    });
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    grid(fig, { x: false });
    axes(fig, { domain: false });
    dots(fig, data, { r: 3, color: '#666', alpha: 0.5 });
    const curve = smooth(data, d3.ticks(...fig.xa.scale.domain(), 80), 0.6);
    band(fig, curve, { color: TAB[0], alpha: 0.25 });
    line(fig, curve.map(([x, , , m]) => [x, m]), { color: TAB[0], width: 2 });
    return fig;
});

add('error-bars', name => {
    const rng = rngFor(name);
    const data = d3.range(25).map(() => {
        const x = 2 + 96 * rng.uniform();
        return { x, y: 30 + 0.4 * x + 4 * rng.normal(), e: 2 + 4 * rng.uniform() };
    });
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: [d3.min(data, d => d.y - d.e), d3.max(data, d => d.y + d.e)] } });
    axes(fig);
    const { ctx } = fig;
    ctx.strokeStyle = '#555';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const d of data) {
        const x = fig.x(round(d.x));
        const [lo, hi] = [fig.y(round(d.y) - d.e), fig.y(round(d.y) + d.e)];
        ctx.moveTo(x, lo);
        ctx.lineTo(x, hi);
        ctx.moveTo(x - 3, lo);
        ctx.lineTo(x + 3, lo);
        ctx.moveTo(x - 3, hi);
        ctx.lineTo(x + 3, hi);
    }
    ctx.stroke();
    dots(fig, data, { r: 4, color: '#222' });
    return fig;
});

add('annotated', name => {
    const rng = rngFor(name);
    const data = d3.range(70).map(() => {
        const x = 10 + 80 * rng.uniform();
        return { x, y: x + 10 * rng.normal() };
    });
    const fig = figure({ name, margin: { top: 56 }, x: { domain: [0, 100] }, y: { domain: [0, 100] } });
    text(fig, 'Measured against predicted', 4, 14, { font: 'bold 14px sans-serif' });
    text(fig, 'Each dot is one sample; the dashed line is y = x', 4, 32, { font: '11px sans-serif', color: '#555' });
    axes(fig, { yTitleTurned: 'Measured' });
    line(fig, [[0, 0], [100, 100]], { color: '#999', width: 1, dash: [4, 3] });
    dots(fig, data, { r: 3.5, color: TAB[3] });
    // labels beside the dots farthest from the line
    const far = d3.range(data.length).sort((i, j) => Math.abs(data[j].y - data[j].x) - Math.abs(data[i].y - data[i].x)).slice(0, 8);
    for (const i of far)
        text(fig, `S${i + 1}`, fig.x(round(data[i].x)) + 6, fig.y(round(data[i].y)) - 6, { font: '11px sans-serif', color: '#333' });
    return fig;
});

add('strip-jitter', name => {
    const rng = rngFor(name);
    const names = ['Control', 'Low', 'Medium', 'High'];
    const data = names.flatMap((g, i) => d3.range(40).map(() => ({ x: i + 1, y: 20 + 6 * i + 5 * rng.normal(), dx: 36 * (rng.uniform() - 0.5) })));
    const fig = figure({ name, x: { type: 'lanes', names }, y: { domain: extent(data, 'y') } });
    grid(fig, { x: false });
    axes(fig);
    dots(fig, data, { r: 3.5, color: 'steelblue', alpha: 0.6 });
    return fig;
});

add('beeswarm', name => {
    const rng = rngFor(name);
    const names = ['Group A', 'Group B', 'Group C'];
    const raw = names.flatMap((g, i) => d3.range(70).map(() => ({ x: i + 1, y: 50 + 8 * i + 10 * rng.normal(), group: g })));
    const fig = figure({ name, dpr: 2, x: { type: 'lanes', names }, y: { domain: extent(raw, 'y') } });
    axes(fig, { domain: false });
    const r = 3;
    const data = [];
    for (const g of names) {
        const lane = raw.filter(d => d.group === g).map(d => ({ ...d, y: round(d.y) }));
        const dx = swarm(lane.map(d => fig.y(d.y)), r);
        lane.forEach((d, k) => data.push({ ...d, dx: dx[k] }));
    }
    dots(fig, data, { r, color: groupColor(CAT, names) });
    return fig;
});

add('box-dots', name => {
    const rng = rngFor(name);
    const names = ['Placebo', 'Drug A', 'Drug B'];
    const data = names.flatMap((g, i) => d3.range(30).map(() => ({ x: i + 1, y: round(12 + 4 * i + 3 * rng.normal()), dx: 24 * (rng.uniform() - 0.5), group: g })));
    const fig = figure({ name, x: { type: 'lanes', names }, y: { domain: extent(data, 'y') } });
    axes(fig);
    const { ctx } = fig;
    const half = 30; // CSS px, half a box's width
    for (const [i, g] of names.entries()) {
        const ys = data.filter(d => d.group === g).map(d => d.y).sort(d3.ascending);
        const [q1, med, q3] = [0.25, 0.5, 0.75].map(p => d3.quantile(ys, p));
        const lo = d3.min(ys.filter(v => v >= q1 - 1.5 * (q3 - q1)));
        const hi = d3.max(ys.filter(v => v <= q3 + 1.5 * (q3 - q1)));
        const cx = fig.x(i + 1);
        ctx.fillStyle = '#e8e8e8';
        ctx.fillRect(cx - half, fig.y(q3), 2 * half, fig.y(q1) - fig.y(q3));
        ctx.strokeStyle = '#444';
        ctx.lineWidth = 1;
        ctx.strokeRect(cx - half, fig.y(q3), 2 * half, fig.y(q1) - fig.y(q3));
        ctx.beginPath();
        ctx.moveTo(cx, fig.y(q3));
        ctx.lineTo(cx, fig.y(hi));
        ctx.moveTo(cx, fig.y(q1));
        ctx.lineTo(cx, fig.y(lo));
        ctx.stroke();
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - half, fig.y(med));
        ctx.lineTo(cx + half, fig.y(med));
        ctx.stroke();
    }
    dots(fig, data, { r: 3.5, color: groupColor(d3.schemeDark2, names), alpha: 0.8 });
    return fig;
});

// Lanes of beeswarms with box plots drawn over them in black, as R's beeswarm and boxplot(add = TRUE) make them: raw
// {y, group} per lane (data units), the lanes' names, the dots' radius r and gap (CSS px, negative to overlap), and
// the box style: half (CSS px, half a box's width), width (its lines'), median (the median line's width), dash (the
// whiskers' dash, [] for solid), cap (CSS px, half a whisker cap's width, 0 for none). The dots beyond the whiskers
// are drawn in their lane's color with outlier's stroke (a color, or none), the rest plain.
function swarmBoxes(fig, raw, names, { r, gap, colors, outlier, box }) {
    const { ctx } = fig;
    const inside = [];
    const outside = [];
    const stats = [];
    for (const [i, g] of names.entries()) {
        const lane = raw.filter(d => d.group === g).map(d => ({ ...d, x: i + 1, y: round(d.y) }));
        const ys = lane.map(d => d.y).sort(d3.ascending);
        const [q1, med, q3] = [0.25, 0.5, 0.75].map(p => d3.quantile(ys, p));
        const lo = d3.min(ys.filter(v => v >= q1 - 1.5 * (q3 - q1)));
        const hi = d3.max(ys.filter(v => v <= q3 + 1.5 * (q3 - q1)));
        stats.push({ cx: fig.x(i + 1), q1, med, q3, lo, hi });
        const dx = swarm(lane.map(d => fig.y(d.y)), r, gap);
        lane.forEach((d, k) => (d.y < lo || d.y > hi ? outside : inside).push({ ...d, dx: dx[k] }));
    }
    const color = groupColor(colors, names);
    dots(fig, inside, { r, color });
    dots(fig, outside, outlier ? { r, color, stroke: outlier.stroke, strokeWidth: outlier.width } : { r, color });
    ctx.strokeStyle = '#000';
    for (const { cx, q1, med, q3, lo, hi } of stats) {
        ctx.lineWidth = box.width;
        ctx.setLineDash(box.dash);
        ctx.beginPath();
        ctx.moveTo(cx, fig.y(q3));
        ctx.lineTo(cx, fig.y(hi));
        ctx.moveTo(cx, fig.y(q1));
        ctx.lineTo(cx, fig.y(lo));
        ctx.stroke();
        ctx.setLineDash([]);
        if (box.cap) {
            ctx.beginPath();
            for (const v of [lo, hi]) {
                ctx.moveTo(cx - box.cap, fig.y(v));
                ctx.lineTo(cx + box.cap, fig.y(v));
            }
            ctx.stroke();
        }
        ctx.strokeRect(cx - box.half, fig.y(q3), 2 * box.half, fig.y(q1) - fig.y(q3));
        ctx.lineWidth = box.median;
        ctx.beginPath();
        ctx.moveTo(cx - box.half, fig.y(med));
        ctx.lineTo(cx + box.half, fig.y(med));
        ctx.stroke();
    }
}

// a sample with heavier tails than the normal's, so that box plots have outliers
const heavy = (rng, mean, sd, share = 0.08, k = 2.5) => mean + sd * rng.normal() * (rng.uniform() < share ? k : 1);

add('swarm-box-oscc', name => {
    // after bench-local's beeswarm-boxplot: gray and red, a thick median, dashed whiskers with solid caps, outliers
    // outlined in black
    const rng = rngFor(name);
    const names = ['Normal', 'Tumor'];
    const raw = [
        ...d3.range(290).map(() => ({ y: heavy(rng, 2.4, 0.9, 0.04, 1.6), group: names[0] })),
        ...d3.range(410).map(() => ({ y: heavy(rng, 4.15, 0.65, 0.1, 1.8), group: names[1] })),
    ];
    const fig = figure({ name, dpr: 2, width: 440, height: 760, x: { type: 'lanes', names }, y: { domain: extent(raw, 'y') } });
    axes(fig);
    swarmBoxes(fig, raw, names, {
        r: 3, gap: 0.5, colors: ['#a0a0a0', '#ff0000'], outlier: { stroke: '#000', width: 1 },
        box: { half: 34, width: 1.5, median: 5, dash: [4, 3], cap: 12 },
    });
    return fig;
});

add('swarm-box-four', name => {
    // four lanes, thin solid whiskers with caps, a medium median, outliers plain
    const rng = rngFor(name);
    const names = ['North', 'East', 'South', 'West'];
    const raw = names.flatMap((g, i) => d3.range([70, 110, 60, 90][i]).map(() => ({ y: heavy(rng, 30 + 5 * i, 6 + i), group: g })));
    const fig = figure({ name, x: { type: 'lanes', names }, y: { domain: extent(raw, 'y') } });
    axes(fig);
    swarmBoxes(fig, raw, names, {
        r: 3.5, gap: 0.5, colors: CAT, outlier: null,
        box: { half: 26, width: 1, median: 3, dash: [], cap: 10 },
    });
    return fig;
});

add('swarm-box-dashed', name => {
    // three lanes of small touching dots, heavy box lines, a very thick median, dotted whiskers without caps,
    // outliers outlined in black
    const rng = rngFor(name);
    const names = ['Wild type', 'Het', 'Knockout'];
    const raw = names.flatMap((g, i) => d3.range([150, 180, 130][i]).map(() => ({ y: heavy(rng, 100 - 12 * i, 14, 0.1), group: g })));
    const fig = figure({ name, dpr: 2, height: 480, x: { type: 'lanes', names }, y: { domain: extent(raw, 'y') } });
    axes(fig, { domain: false });
    swarmBoxes(fig, raw, names, {
        r: 2.5, gap: 0, colors: TAB, outlier: { stroke: '#000', width: 1.5 },
        box: { half: 30, width: 2, median: 7, dash: [2, 2], cap: 0 },
    });
    return fig;
});

add('swarm-box-pair', name => {
    // two lanes of large dots overlapping a little, long dashes with caps, outliers outlined in black
    const rng = rngFor(name);
    const names = ['Before', 'After'];
    const raw = names.flatMap((g, i) => d3.range(80).map(() => ({ y: heavy(rng, 0.5 + 0.3 * i, 0.12, 0.15), group: g })));
    const [y0, y1] = extent(raw, 'y');
    const pad = 0.05 * (y1 - y0); // keeps the lowest outlier off the x axis
    const fig = figure({ name, x: { type: 'lanes', names }, y: { domain: [y0 - pad, y1 + pad] } });
    axes(fig);
    swarmBoxes(fig, raw, names, {
        r: 4, gap: -1, colors: ['#7b3294', '#1b9e77'], outlier: { stroke: '#000', width: 1 },
        box: { half: 40, width: 1, median: 4, dash: [6, 4], cap: 16 },
    });
    return fig;
});

add('swarm-box-ringed', name => {
    // outliers in thick black rings stroked on the dots' own edge, as R's pch 21 with a heavy lwd draws them (bench-local
    // beeswarm-boxplot): the fill shows to 4 px of 7; a gray lane, whose page, fill and black lie on one line
    const rng = rngFor(name);
    const names = ['Control', 'Dose A', 'Dose B'];
    const raw = names.flatMap((g, i) => d3.range([45, 55, 50][i]).map(() => ({ y: heavy(rng, 20 + 4 * i, 4, 0.3, 2.8), group: g })));
    const fig = figure({ name, width: 720, height: 620, x: { type: 'lanes', names }, y: { domain: extent(raw, 'y') } });
    axes(fig);
    swarmBoxes(fig, raw, names, {
        r: 7, gap: 0.5, colors: ['#9a9a9a', '#e41a1c', '#377eb8'], outlier: { stroke: '#000', width: 6 },
        box: { half: 34, width: 1.5, median: 4, dash: [5, 3], cap: 12 },
    });
    return fig;
});

add('quadrants', name => {
    const rng = rngFor(name);
    const data = d3.range(180).map(() => {
        const x = 0.9 * rng.normal();
        return { x, y: -0.5 * x + 0.8 * rng.normal() };
    });
    const fig = figure({ name, x: { domain: extent(data, 'x') }, y: { domain: extent(data, 'y') } });
    axes(fig);
    line(fig, [[0, fig.ya.scale.domain()[0]], [0, fig.ya.scale.domain()[1]]], { color: '#888', width: 1, dash: [4, 4] });
    line(fig, [[fig.xa.scale.domain()[0], 0], [fig.xa.scale.domain()[1], 0]], { color: '#888', width: 1, dash: [4, 4] });
    dots(fig, data, { r: 3.5, color: TAB[6], alpha: 0.75 });
    return fig;
});

// --- run ---

const out = [];
const figures = document.getElementById('figures');
for (const { name, draw } of FIGURES) {
    const fig = draw(name);
    out.push(finish(fig));
    const el = document.createElement('figure');
    const cap = document.createElement('figcaption');
    cap.textContent = `${name} (${fig.rows.length} dots, ${fig.dpr}x)`;
    el.append(cap, fig.canvas);
    figures.append(el);
}
document.getElementById('status').textContent = `${out.length} figures`;
window.benchD3 = out;
