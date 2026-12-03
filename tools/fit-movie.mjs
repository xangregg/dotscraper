// A close-up movie (GIF) of one dot family's fit: the image alone, then the Hough candidates, the refinement sweeps
// sliding them into place, each dot the births add (in orange for a few frames), and the dots the fit ends with.
// Each fitted dot is drawn as a ring of the fitted radius over the image; dots on top of one another (ties) as
// nested rings, so a stack of three reads as three.
//
//   node tools/fit-movie.mjs <image> [--family k] [--crop x,y,w,h | --window w,h] [--scale n] [--pixels]
//                            [--out a.gif] [--sheet b.png]
//
// --crop is in image px; without it, the window of --window px (default 180,120; one number for a square) where the
// most dots are born. The default scale is 4: at 7, alpha-heavy's soft-edged dots (r 4 px) looked blurry.
// --pixels enlarges the image as squares, each the source pixel's own color, instead of smoothing between them.
// --sheet also writes five stills side by side: the image, the candidates, before the first birth, mid-births, and
// the end. The steps come from fit.js fitDots' opts.onStep. A family fitted again larger (doubled dots) is shown from
// its last start. bench-d3/alpha-heavy.png is a good subject: 551 candidates, 800 dots, all found, its stacks of
// 2 to 4 dots each showing one ring at first. GIF keeps 256 colors, ample for a translucent family on a page.

import { parseArgs } from 'node:util';
import { writeFileSync } from 'node:fs';
import { basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readImage, writePng } from './png.mjs';
import { encodeGif } from './gif.mjs';
import { scanFamilies, familyClips, maskOptions, excludedBoxes, fitInput } from '../src/core/extract.js';
import { detectAxes, plotBounds } from '../src/core/axes.js';
import { buildMask } from '../src/core/layers.js';
import { fitDots } from '../src/core/fit.js';
import { jpegNoise } from '../src/core/jpeg.js';
import { pageStroke } from '../src/core/stroke.js';

const DEFAULT_WINDOW = [180, 120]; // image px, w and h of the window found by its births (3:2, 720 × 480 at 4×)
const WINDOW_STEP = 5; // image px between the squares tried
const DEFAULT_SCALE = 4; // output px per image px
const RING_COLOR = [40, 40, 40];
const NEW_COLOR = [230, 90, 10];
const RING_WIDTH = 1.5; // output px
const NEW_RING_WIDTH = 2.5; // output px
const CENTER_RADIUS = 1.2; // output px, the dot marking a center
const TIE_RADII = 0.35; // × r: dots this close are drawn as a tie, nested
const TIE_STEP = 3.5; // output px between nested rings
const TWEEN = 3; // frames for a sweep's moves
const FRESH_FRAMES = 6; // frames a new dot stays orange
const HOLD_START = 200; // 1/100 s: the image alone, before any circle
const HOLD_CANDIDATES = 150; // 1/100 s
const SWEEP_DELAY = 7; // 1/100 s per tween frame
const BIRTH_DELAY = 8; // 1/100 s per birth
const HOLD_END = 400; // 1/100 s
const PALETTE_BITS = 5; // per channel, for counting colors
const SHEET_GAP = 10; // output px between stills

/**
 * One family's fit, step by step, as extract.js extractAll fits it.
 *
 * @param {{width: number, height: number, data: Uint8ClampedArray}} source  the image as decoded
 * @param {boolean} jpeg  a JPEG file
 * @param {number} family  the family's index in the scan
 * @returns {{radius: number, steps: import('../src/core/fit.js').FitStep[], dots: {x: number, y: number}[]}}
 *   radius px, the fitted one; steps from the last start (candidates) on; the fit's final dots, px
 */
export function recordFit(source, jpeg, family) {
    const axes = detectAxes(source);
    const { work, prepared } = scanFamilies(source, { jpeg, tryNoisy: !jpeg && jpegNoise(source).likely, bounds: plotBounds(axes) });
    const est = prepared.estimates[family];
    if (!est?.style)
        throw new Error(`no family ${family} to fit (the scan found ${prepared.estimates.length})`);
    const clips = familyClips(axes, prepared.estimates.map(e => ({ D: e.D, radius: e.style.radius })), work.width, work.height);
    const stroke = pageStroke(work, prepared.estimates);
    const layers = buildMask(est.image, est, maskOptions(axes, excludedBoxes(work, est.style.radius), clips[family], stroke.mask));
    let steps = [];
    const onStep = s => {
        if (s.kind === 'candidates')
            steps = [];
        steps.push(s);
    };
    const fit = fitDots(fitInput(est.image, est, layers.mask), { onStep });
    return { radius: fit.radius, steps, dots: fit.dots };
}

/**
 * The window where the most dots are born.
 *
 * @param {import('../src/core/fit.js').FitStep[]} steps
 * @param {number} width  px, the image's
 * @param {number} height  px
 * @param {number[]} size  [w, h], px; cut to the image
 * @returns {number[]}  [x, y, w, h], image px
 */
export function busiestWindow(steps, width, height, size) {
    const born = steps.filter(s => s.kind === 'birth').map(s => s.site);
    const w = Math.min(size[0], width);
    const h = Math.min(size[1], height);
    let best = [-1, 0, 0];
    for (let y = 0; y + h <= height; y += WINDOW_STEP) {
        for (let x = 0; x + w <= width; x += WINDOW_STEP) {
            const n = born.filter(b => b.x >= x && b.x < x + w && b.y >= y && b.y < y + h).length;
            if (n > best[0])
                best = [n, x, y];
        }
    }
    return [best[1], best[2], w, h];
}

/**
 * The movie's frames: the crop scaled up (bilinear, or as squares with opts.pixels), the dots drawn over it. A step
 * that changes nothing in the crop (a birth elsewhere) adds no frame.
 *
 * @param {{width: number, height: number, data: Uint8ClampedArray}} source
 * @param {import('../src/core/fit.js').FitStep[]} steps  from candidates on
 * @param {number} radius  px
 * @param {number[]} crop  [x, y, w, h], image px
 * @param {number} scale  output px per image px
 * @param {{pixels?: boolean}} [opts]  pixels: each source pixel a square of its own color
 * @returns {{width: number, height: number, frames: {rgb: Float32Array, delay: number}[], stills: number[]}}
 *   rgb 0–255 per output pixel; delay 1/100 s; stills: the frames for a contact sheet
 */
export function movieFrames(source, steps, radius, crop, scale, opts = {}) {
    const [x0, y0, w, h] = crop;
    const OW = Math.round(w * scale);
    const OH = Math.round(h * scale);
    const base = upscale(source, x0, y0, OW, OH, scale, opts.pixels);
    const inView = d => d.x > x0 - radius && d.y > y0 - radius && d.x < x0 + w + radius && d.y < y0 + h + radius;
    const draw = (dots, fresh) => {
        const img = Float32Array.from(base);
        const placed = [];
        for (const d of dots) {
            if (!inView(d))
                continue;
            const tie = placed.filter(p => Math.hypot(p.x - d.x, p.y - d.y) < TIE_RADII * radius).length;
            placed.push(d);
            const isNew = fresh.has(d.id);
            const cx = (d.x - x0) * scale;
            const cy = (d.y - y0) * scale;
            ring(img, OW, OH, cx, cy, radius * scale - tie * TIE_STEP, isNew ? NEW_RING_WIDTH : RING_WIDTH, isNew ? NEW_COLOR : RING_COLOR);
            ring(img, OW, OH, cx, cy, CENTER_RADIUS, 2 * CENTER_RADIUS, isNew ? NEW_COLOR : RING_COLOR);
        }
        return img;
    };
    const frames = [{ rgb: Float32Array.from(base), delay: HOLD_START }];
    const fresh = new Map(); // id → frames left in orange
    let shown = ''; // what the last frame drew: the dots in view and the new ones
    const push = (dots, delay) => {
        const key = dots.filter(inView).map(d => `${d.id}:${d.x.toFixed(2)},${d.y.toFixed(2)}${fresh.has(d.id) ? '*' : ''}`).join(' ');
        if (key === shown)
            return;
        shown = key;
        frames.push({ rgb: draw(dots, fresh), delay });
        for (const [id, n] of fresh) {
            if (n <= 1)
                fresh.delete(id);
            else
                fresh.set(id, n - 1);
        }
    };
    let prev = [];
    let firstBirth = -1;
    for (const s of steps) {
        if (s.kind === 'candidates') {
            push(s.dots, HOLD_CANDIDATES);
            prev = s.dots;
            continue;
        }
        if (s.kind === 'birth') {
            if (inView(s.site))
                fresh.set(s.site.id, FRESH_FRAMES);
            if (firstBirth < 0 && inView(s.site))
                firstBirth = frames.length;
            push(s.dots, BIRTH_DELAY);
        }
        else {
            const was = new Map(prev.map(d => [d.id, d]));
            for (let k = 1; k <= TWEEN; k++) {
                const t = k / TWEEN;
                push(s.dots.map(d => {
                    const p = was.get(d.id);
                    return p ? { id: d.id, x: p.x + t * (d.x - p.x), y: p.y + t * (d.y - p.y) } : d;
                }), SWEEP_DELAY);
            }
        }
        prev = s.dots;
    }
    fresh.clear();
    shown = '';
    push(prev, HOLD_END);
    const last = frames.length - 1;
    const beforeBirths = firstBirth > 0 ? firstBirth - 1 : 1;
    return { width: OW, height: OH, frames, stills: [0, 1, beforeBirths, Math.round((beforeBirths + last) / 2), last] };
}

// the crop at (x0, y0) scaled up to OW × OH, RGB: bilinear, or with `pixels` nearest (squares)
function upscale(source, x0, y0, OW, OH, scale, pixels) {
    const out = new Float32Array(OW * OH * 3);
    const at = (x, y, c) => source.data[4 * (Math.min(source.height - 1, Math.max(0, y)) * source.width + Math.min(source.width - 1, Math.max(0, x))) + c];
    for (let Y = 0; Y < OH; Y++) {
        for (let X = 0; X < OW; X++) {
            if (pixels) {
                const ix = Math.floor(x0 + (X + 0.5) / scale);
                const iy = Math.floor(y0 + (Y + 0.5) / scale);
                for (let c = 0; c < 3; c++)
                    out[3 * (Y * OW + X) + c] = at(ix, iy, c);
                continue;
            }
            const fx = x0 + (X + 0.5) / scale - 0.5;
            const fy = y0 + (Y + 0.5) / scale - 0.5;
            const ix = Math.floor(fx);
            const iy = Math.floor(fy);
            const ax = fx - ix;
            const ay = fy - iy;
            for (let c = 0; c < 3; c++)
                out[3 * (Y * OW + X) + c] = (1 - ay) * ((1 - ax) * at(ix, iy, c) + ax * at(ix + 1, iy, c)) + ay * ((1 - ax) * at(ix, iy + 1, c) + ax * at(ix + 1, iy + 1, c));
        }
    }
    return out;
}

// an antialiased ring, its coverage by the distance from the circle
function ring(img, OW, OH, cx, cy, rad, width, color) {
    const ext = rad + width + 1;
    for (let Y = Math.max(0, Math.floor(cy - ext)); Y < Math.min(OH, Math.ceil(cy + ext)); Y++) {
        for (let X = Math.max(0, Math.floor(cx - ext)); X < Math.min(OW, Math.ceil(cx + ext)); X++) {
            const d = Math.abs(Math.hypot(X + 0.5 - cx, Y + 0.5 - cy) - rad);
            const a = Math.min(1, Math.max(0, width / 2 + 0.5 - d));
            if (a <= 0)
                continue;
            for (let c = 0; c < 3; c++)
                img[3 * (Y * OW + X) + c] = (1 - a) * img[3 * (Y * OW + X) + c] + a * color[c];
        }
    }
}

/**
 * One palette for all frames: the ring colors, then the most common colors (counted at PALETTE_BITS per channel),
 * and last a transparent entry no pixel uses.
 *
 * @param {{rgb: Float32Array}[]} frames
 * @returns {{palette: number[][], transparent: number, indexed: Uint8Array[]}}
 */
export function quantize(frames) {
    const shift = 8 - PALETTE_BITS;
    const keyOf = (r, g, b) => (r >> shift) << (2 * PALETTE_BITS) | (g >> shift) << PALETTE_BITS | (b >> shift);
    const counts = new Map();
    for (const { rgb } of frames) {
        for (let p = 0; p < rgb.length; p += 3) {
            const k = keyOf(rgb[p], rgb[p + 1], rgb[p + 2]);
            counts.set(k, (counts.get(k) ?? 0) + 1);
        }
    }
    const mask = (1 << PALETTE_BITS) - 1;
    const half = 1 << (shift - 1);
    const common = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 253)
        .map(([k]) => [((k >> (2 * PALETTE_BITS)) & mask) << shift | half, ((k >> PALETTE_BITS) & mask) << shift | half, (k & mask) << shift | half]);
    const colors = [RING_COLOR, NEW_COLOR, ...common];
    const cache = new Map();
    const nearest = (r, g, b) => {
        const k = Math.round(r) << 16 | Math.round(g) << 8 | Math.round(b);
        let best = cache.get(k);
        if (best !== undefined)
            return best;
        let bestD = Infinity;
        colors.forEach((c, i) => {
            const d = (c[0] - r) ** 2 + (c[1] - g) ** 2 + (c[2] - b) ** 2;
            if (d < bestD) {
                bestD = d;
                best = i;
            }
        });
        cache.set(k, best);
        return best;
    };
    const indexed = frames.map(({ rgb }) => {
        const idx = new Uint8Array(rgb.length / 3);
        for (let p = 0; p < idx.length; p++)
            idx[p] = nearest(rgb[3 * p], rgb[3 * p + 1], rgb[3 * p + 2]);
        return idx;
    });
    return { palette: [...colors, [255, 0, 255]], transparent: colors.length, indexed };
}

function writeSheet(path, movie) {
    const { width: W, height: H } = movie;
    const n = movie.stills.length;
    const SW = n * W + (n - 1) * SHEET_GAP;
    const data = new Uint8ClampedArray(SW * H * 4).fill(255);
    movie.stills.forEach((f, j) => {
        const rgb = movie.frames[f].rgb;
        for (let p = 0; p < W * H; p++) {
            const q = 4 * (Math.floor(p / W) * SW + p % W + j * (W + SHEET_GAP));
            data[q] = rgb[3 * p];
            data[q + 1] = rgb[3 * p + 1];
            data[q + 2] = rgb[3 * p + 2];
        }
    });
    writePng(path, { width: SW, height: H, data });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    const { values, positionals } = parseArgs({
        allowPositionals: true,
        options: {
            family: { type: 'string', default: '0' },
            crop: { type: 'string' },
            window: { type: 'string', default: DEFAULT_WINDOW.join(',') },
            scale: { type: 'string', default: String(DEFAULT_SCALE) },
            pixels: { type: 'boolean', default: false },
            out: { type: 'string' },
            sheet: { type: 'string' },
        },
    });
    const file = positionals[0];
    if (!file) {
        console.error('usage: node tools/fit-movie.mjs <image> [--family k] [--crop x,y,w,h | --window w,h] [--scale n] [--pixels] [--out a.gif] [--sheet b.png]');
        process.exit(1);
    }
    const source = readImage(file);
    const { radius, steps, dots } = recordFit(source, /\.jpe?g$/i.test(file), Number(values.family));
    const size = values.window.split(',').map(Number);
    const crop = values.crop ? values.crop.split(',').map(Number) : busiestWindow(steps, source.width, source.height, size.length === 1 ? [size[0], size[0]] : size);
    const movie = movieFrames(source, steps, radius, crop, Number(values.scale), { pixels: values.pixels });
    const { palette, transparent, indexed } = quantize(movie.frames);
    const out = values.out ?? `${basename(file).replace(/\.[^.]+$/, '')}-fit.gif`;
    writeFileSync(out, encodeGif(movie.width, movie.height, palette, indexed.map((indices, i) => ({ indices, delay: movie.frames[i].delay })), transparent));
    if (values.sheet)
        writeSheet(values.sheet, movie);
    const seconds = movie.frames.reduce((a, f) => a + f.delay, 0) / 100;
    console.log(`${out}: ${movie.frames.length} frames, ${movie.width} × ${movie.height} px, ${seconds.toFixed(1)} s; crop ${crop.join(',')} px; `
        + `${steps[0].dots.length} candidates, ${steps.filter(s => s.kind === 'birth').length} births, ${dots.length} dots, r ${radius.toFixed(2)} px`);
}
