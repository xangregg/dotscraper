// The fit (PLAN.md §2.4, stage 5): find the set of dot centers whose rendering best reproduces the image.
//
// Objective: Σ_p w_p ρ(t_p − t̂_p) + λ·N. t is a pixel's distance from the background along the family's color line
// (all a translucent family's information lies on it; off-line pixels are masked), t̂ the same for the rendered
// model, w_p = 0 on the mask, ρ the Huber loss (rims of resampled and canvas-drawn dots misfit by tens of units in
// single pixels whatever the position, so they must not dominate), and λ the cost of a dot: DOT_COST_PIXELS pixels
// each DOT_COST_STEP units wrong. λ is absolute, not a fraction of the first level step: in a stack n deep one
// more dot changes the color only (1 − α)^n as much as the first does (α 0.3, n 6: 0.12), and such a dot must
// still be able to pay for itself.
//
// Steps: candidates from a Hough vote with the known radius (each visible edge arc votes for its own center, which
// finds dots inside clusters where blob detection fails); then rounds of compass-search refinement of each center,
// births where the residual says a level is missing (coincident dots), splits and relocations of opaque dots that
// stand for two or between two, deaths and merges where they lower the objective, and a global radius refit. Everything is incremental: a change re-renders and re-scores only the
// patch it touches.

import { createDotModel, renderDots, solidImage, gaussianKernel, pixelCoverage } from './render.js';
import { createOutlineModel } from './outline.js';
import { colorDistance } from './image.js';
import { upperMedian } from './stats.js';

const HUBER_DELTA = 3; // t units (0–255 scale): residuals beyond this count linearly
const DOT_COST_PIXELS = 20; // λ = this many pixels …
const DOT_COST_STEP = 10; // … each this many t units wrong
// Fewer doubles (fitDots' opts.fewerDoubles, the app's checkbox): a dot pays λ more by this many times the share of
// its disc it shares with the nearest dot of its family, and its neighbors' prices count in each change. One dot
// found twice is the commonest extra (lines or text in the dots' color beside a dot, blur, a JPEG's ringing), and
// two dots far enough apart to show apart cost what they did; real ties and close pairs are lost with it. Full
// benchmark against the fit without it: at 4, 444 extras → 263 and 906 misses → 1002 (68 rows changed); at 10,
// 195 and 1221 (pathogen's ties 30 → 100 missed, bench2's opaque sets twice as many).
const DOUBLE_PRICE = 4;
const COMPASS_STEPS = [2, 1, 0.5, 0.25, 0.125, 0.0625]; // px
const FIRST_SWEEP_STEP = 1; // index into COMPASS_STEPS where the first sweep starts (1 px: Hough centers are
                            // within about a pixel); births start at 0, from a box center
const RESWEEP_FIRST_STEP = 2; // index into COMPASS_STEPS where later sweeps start (0.5 px)
const NEIGHBOR_RADII = 2.2; // × r: a dot this close to one that moved is refined again
const MAX_SWEEPS = 8; // refinement sweeps per round
const CONVERGED_MOVE = 0.05; // px: a sweep moving no dot farther than this ends the round's refinement
export const MAX_ROUNDS = 6; // rounds of refine, birth, death, merge
const HOUGH_GRAD_MIN = 0.08; // levels per px: weaker gradients don't vote
const HOUGH_SMOOTH = 1; // px, Gaussian smoothing of the accumulator before peak finding
const HOUGH_PEAK_RADIUS = 2.5; // px: votes within this of a peak are its mass
const HOUGH_MIN_ARC = 0.2; // fraction of the circumference a peak's mass must reach
const HOUGH_NMS_RADII = 0.3; // × r: of two peaks closer than this, the smaller is dropped
const NMS_CELL = 1.01; // × that distance: the width of the grid cells the kept peaks are looked up in
// Outline-only dots (ringCenters): the ring's mid-radius circle is sampled at this many points, and a center needs
// this mean count on it: a ring a quarter seen for births, on the residual; the first candidates need more, since
// in a dense stack the arcs of neighbors add up to spurious centers (pathogen at 0.25: 1125 candidates for 583
// dots, 668 of them later removed, and 80 s of a 106 s fit spent on them)
const RING_SAMPLES = 48;
const RING_MIN_ARC = 0.15;
const RING_MIN_ARC_FIRST = 0.5;
// An outlined dot's own fill value (fitFill) is read this far inside its fill, from at least this many pixels it is
// on top of, and changed only by more than this
const FILL_FIT_INSET = 1.5; // px
const FILL_FIT_MIN_PIXELS = 8;
const FILL_FIT_TOL = 1; // t units
const BIRTH_MIN_LEVELS = 0.2; // mean missing dots over a dot-sized box to try a birth there
// Missing dots are counted per pixel in units of what one more dot would change there; where that is below this
// (very deep stacks, where the colors no longer separate) the pixel can't show a missing dot.
const BIRTH_MIN_STEP = 3; // t units
const BIRTH_BOX_RADII = 0.7; // × r, half side of the box (inscribed in the disc)
const BIRTH_MIN_SUPPORT = 0.3; // fraction of the box that must be unmasked
// A dot whose middle is under a line shows only its rims, outside the inscribed box: a second pass uses a box the
// size of the dot's bounding square, with less support required.
const BIRTH_WIDE_BOX_RADII = 1;
const BIRTH_WIDE_MIN_SUPPORT = 0.15;
const BIRTH_TABU_RADII = 0.5; // × r: failed birth sites are not retried within this
// While a dot is missing its neighbors drift to cover part of its area, so a birth is judged after they re-settle
// (dog-ages: adding a missing dot alone raised the loss by 13 000; with its neighbors refined it fell by 44 000).
// Their moves are limited so a snapshot of the neighborhood can undo a rejected birth.
const BIRTH_NEIGHBOR_MOVE_RADII = 0.5; // × r, max distance a neighbor may move while a birth is judged
const MAX_BIRTHS_PER_ROUND = 200;
// Outlined dots of a few fill colors: a dot under others whose ring is mostly hidden can still show a patch of its
// fill that no fitted dot covers, too little ring for ringCenters to find it (mitochondria: crescents of 20–180 px of
// fill in its swarms' cores). Each such patch is tried as a dot at its deepest pixel. A patch must be thick (its
// deepest pixel this far from its edge, in city-block distance) and large enough: a fill's gray in antialiased text
// and lines is thin.
const PATCH_MIN_DEPTH_RADII = 0.3; // × r
const PATCH_MIN_AREA_RADII2 = 0.15; // × r², px
// An opaque dot less visible than this is supported by too little of itself to report: faint antialiased rims of
// another family's dots made 2–12% visible phantoms (synthetic swarm). Not applied to translucent families, whose
// rims are read along their own color line: dots under the curve preset's black line, under 15% visible but
// correctly found from their rims, were lost when it was.
const MIN_VISIBLE_OPAQUE = 0.15;
// An outlined dot needs this much of itself unmasked: a ring under a mask can't be told from no ring, and dots
// beside pathogen's y-axis ticks, 3–10% unmasked, explained the ticks' gray fringes
const MIN_VISIBLE_OUTLINE = 0.3;
// An opaque dot's visible interior must be filled: text in a dot family's color (Laser: black labels, "0", "O",
// "S") explained enough of a glyph's ring for a dot to pay for itself, but glyphs are hollow.
const FILL_RADII = 0.75; // × r, the interior checked
const MIN_FILL_OPAQUE = 0.85; // share of its visible pixels at least FILL_LEVEL of the dot's color
// a dot's interior reads near 1; another family's dot that is a blend of this one's color with the background
// reads part way (nicest language: pink is red at 0.47 on beige, and red dots were fitted on pink ones)
const FILL_LEVEL = 0.75;
// The check needs this many visible interior pixels; a share of the interior was too lenient (nicest language:
// phantom gray dots on its antialiased title were 22–34% visible and skipped the check)
const FILL_MIN_SEEN = 8; // px
const MERGE_RADII = 0.35; // × r: dots closer than this are tried as one
// A dot is tried as two when the loss over its patch is at least this many λ and this many times the median dot's:
// kept splits were 4.4–12 times the median (bench2 solid-opaque: 3.1–15.5 λ against 0.7; violin, a JPEG whose every
// patch carries noise: 59–107 λ against 13), and trying every patch over λ made violin's fit 5 times slower
const SPLIT_MIN_LOSS_LAMBDAS = 1;
const SPLIT_MIN_LOSS_MEDIANS = 4;
const SPLIT_TABU_RADII = 0.25; // × r: a dot that failed to split isn't tried again until it moves this far
const SPLIT_OFFSET_RADII = 0.4; // × r: each half starts this far from the dot
const SPLIT_DIRECTIONS = 4; // directions tried, over half a turn
// Relocations (opaque dots): a dot whose interior shows the page is tried at the best place near it. Measured on
// bench-r2 gg-overlap, missing ink within RELOCATE_INSET of the rim: 0.94–3.13 px for the 5 dots 1.3–6 px from their
// truth, at most 0.57 (median 0.22) for the 235 within 0.5 px of theirs. The objective decides each move, so the
// candidates may be loose: they only cost time.
const RELOCATE_INSET = 0.5; // px inside the rim: antialiased rim pixels show the page whatever the position
const RELOCATE_MIN_MEDIANS = 2; // a candidate's missing ink is over this many times the median dot's …
const RELOCATE_MIN_DEFICIT = 0.5; // … and over this many px (a clean fit's median is near 0)
const RELOCATE_REACH_RADII = 1.5; // × r, how far from the dot the new place is looked for
const RELOCATE_GRID_RADII = 0.15; // × r, the spacing of the places tried (1 px at gg-overlap's 6.8)
const RELOCATE_MIN_MOVE = 2; // px: a best place nearer than this is refinement's to find (its largest step)
const RELOCATE_MAX_PER_ROUND = 50; // candidates tried per round, worst first
const RADIUS_SEARCH = 1; // px either side of the estimated radius
const RADIUS_TOL = 0.01; // px
const UNCERTAINTY_STEP = 0.25; // px, finite-difference step for the curvature
const FLAG_MARGIN = 3; // flag a dot whose removal costs less than this × λ
const FLAG_VISIBLE = 0.5; // flag a dot less than this fraction visible
// fitDots: an opaque fit with more than this share of its dots flagged close is refit with a larger radius
const DOUBLED_MAX_SHARE = 0.4;
const DOUBLED_RADIUS_STEP = 0.5; // px
const DOUBLED_MAX_BUMPS = 3;
// … and one with at least COINCIDENT_MIN_PAIRS pairs of dots within COINCIDENT_RADII × r of each other, kept when the
// fit's objective improves: no two opaque dots can be told apart that close, so the disc is too small for the dots
// (phase1's 82 gray at 19.1 px: 6 such pairs and 12 close of 31, under the share; at 19.6, 25 dots, none, and the
// objective 5% lower)
const COINCIDENT_RADII = 0.15;
const COINCIDENT_MIN_PAIRS = 3;
// a round that leaves every dot within this of where the last left it repeats it: the rounds end (fitOnce)
const SAME_ROUND_RADII = 0.25; // × r
// Outlined dots whose rings and fills are this opaque hide what is under them, and one under another within
// COINCIDENT_RADII × r is hidden but for a sliver of its ring. It still pays for itself where the image's rings are
// wider or softer than the model's, a JPEG's: the sliver widens the upper dot's ring, and a black ring is 442 t units
// against the 10 a dot's cost is counted in (grapes: 8 of 70 dots, each 0.07–0.20 px from the one over it; the real
// pairs there are 4.2 px apart and more). Such a dot goes with the deaths.
const HIDING_ALPHA = 0.95;
// Plain opaque dots, blurred or JPEG ones: two of one family closer than MERGE_OPAQUE_RADII × r are often one dot
// whose edge the model doesn't fit. λ is about one pixel wrong by the full contrast, so such a sliver pays for a
// second dot (tegner: 13 doubles 0.01–0.19 r from a found dot, removal margins 1.4–42 λ). No style fits them singly:
// at the truth's places the objective is least at the fit's radius and blur, and births still add 10; at 0.5 px
// more, none, but real dots die. So at the end of the fit such a pair goes as one when one dot fits its patch worse
// by less than MERGE_OPAQUE_MEDIANS times the median dot's loss: what a dot there typically misfits anyway. Measured
// (the rise over the median): tegner's 16 pairs 0.03–1.14, reward's teal 0.07–2.25, crimson 0.19–0.75, where the
// exact renderings' near-ties are 2.5–60 (bench2's opaque sets), 1.2–6.5 (autocor1) and 0.97–9.3 (gg-many). Merged
// whatever the rise, the full benchmark lost 62 real dots for 110 extras, mostly those near-ties.
const MERGE_OPAQUE_RADII = 0.25;
const MERGE_OPAQUE_MEDIANS = 1;
// flag a dot this close to another of its family (× r): in the view the two marks are one, and for opaque dots one
// dot counted twice looks like this (comment1: white outlines the opaque model lacks gave 10 pairs 0.1–2 px apart, 8
// of them one dot). Real ties get it too; translucent ones show in the levels. Half of MERGE_RADII, so that only dots
// nearly in one place are flagged: on nine images with truth, of the pairs 0.175–0.35 r apart 5 of 52 held an extra
// dot (comment1's one, shannon's four, 0.18–0.23 r), of those closer 10 of 42 (bench2 large-dots: 33 dots flagged, 60
// at MERGE_RADII, all real). The fit's own tests of pairs (the doubled radius, ringless ties) read them at
// MERGE_RADII.
export const FLAG_CLOSE_RADII = 0.175;
// Translucent dots with an outline: a dot whose ring the image doesn't show is no dot (ringless). Richness: a
// confidence band in the color of one dot, exactly, and a line of the full color through it, were filled with dots,
// 170 found for 48; a band has no ring. A dot's ring shows as a step in the residual from just inside it to the rim:
// none where the image has the ring the model draws, minus the ring's own contribution where it has none. The step
// is read in RING_SECTORS sectors round the dot, each as the share of the ring shown (1: as modeled, 0: none), and
// the dot's is their median: other marks crossing a rim (the line, another dot's ring) spoil a few sectors, and
// whatever lies under the whole dot (the band itself) is in both terms and drops out. Measured on richness's first
// fit: the 48 dots 0.43 to 2.29 (median 1.02), the 122 others −2.1 to 1.4 (median −0.19, ninth decile 0.45).
// Dots under RING_MIN_SHOWN go, and the rest are read again until none does (richness: 57 left, the 48 among them;
// at 0.35, 108 left; at 0.65, 53 with 47 of the 48; by the sectors' mean, 59 with 45).
// (Those numbers are of the step as first read, without what lies under the dot taken off: k in ringShown.)
const RING_SECTORS = 12;
const RING_MIN_SECTORS = 6; // sectors needed with RING_SECTOR_MIN_PIXELS of rim and of inside unmasked
const RING_SECTOR_MIN_PIXELS = 2; // px (summed coverage)
const RING_MIN_SHOWN = 0.5;
// (the step is predicted without the blur: not for rings narrower than this many blurs)
const RING_MIN_WIDTH_BLURS = 2;
// Once ringless dots have gone, what they explained (the band) is missing from the model, and a dot left to explain
// it under a real one, or where too little of its ring can be read, shows by its fill: the model lacks no more
// layers inside it than just outside its rim (fillShown: 1 for a dot, 0 for none). Richness, read in t: the 51 dots
// 0.88 to 1.67, the four others −0.00 to 0.20; bench2 stroked-dots' 204, where nothing goes, 0.78 to 1.18.
const FILL_OUTSIDE = [1.5, 4.5]; // px beyond the rim (and two blurs): just outside the dot
const FILL_MIN_SHOWN = 0.5;
const UNDER_SMOOTH = 3; // px either way: the box the missing layers are averaged over
const LACKING_MAX = 4; // layers the model may be read as lacking, or having too many, at a pixel
const T_MIN = 1e-3; // least transmittance read
const T_BISECTIONS = 20; // halvings in reading a pixel's transmittance
const PROGRESS_INTERVAL = 150; // ms between progress reports

function huber(r) {
    const a = Math.abs(r);
    return a <= HUBER_DELTA ? 0.5 * r * r : HUBER_DELTA * (a - 0.5 * HUBER_DELTA);
}

/**
 * The pixels that vote in houghCenters, which don't depend on the radius: each unmasked pixel (with its 8 neighbors)
 * whose Sobel gradient of D is at least HOUGH_GRAD_MIN, with the gradient's direction and size. A scan over radii
 * computes it once (on kite1's 2.8 Mpx, about half of each call).
 *
 * @param {Float32Array} D  overlap count, NaN off the color line
 * @param {Uint8Array} weight  1 where the fit may look
 * @param {number} width
 * @param {number} height
 * @returns {{p: Int32Array, ux: Float64Array, uy: Float64Array, g: Float64Array}}  g in levels per px
 */
export function houghGradient(D, weight, width, height) {
    const ps = [];
    const uxs = [];
    const uys = [];
    const gs = [];
    for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
            const p = y * width + x;
            let ok = true;
            for (let dy = -1; dy <= 1 && ok; dy++) {
                for (let dx = -1; dx <= 1 && ok; dx++) {
                    const q = p + dy * width + dx;
                    if (!weight[q] || Number.isNaN(D[q]))
                        ok = false;
                }
            }
            if (!ok)
                continue;
            // Sobel, scaled to levels per px
            const gx = (D[p - width + 1] + 2 * D[p + 1] + D[p + width + 1] - D[p - width - 1] - 2 * D[p - 1] - D[p + width - 1]) / 8;
            const gy = (D[p + width - 1] + 2 * D[p + width] + D[p + width + 1] - D[p - width - 1] - 2 * D[p - width] - D[p - width + 1]) / 8;
            const g = Math.hypot(gx, gy);
            if (g < HOUGH_GRAD_MIN)
                continue;
            ps.push(p);
            uxs.push(gx / g);
            uys.push(gy / g);
            gs.push(g);
        }
    }
    // (doubles, as the vote used before the split: Float32 directions moved votes enough to change fits)
    return { p: Int32Array.from(ps), ux: Float64Array.from(uxs), uy: Float64Array.from(uys), g: Float64Array.from(gs) };
}

/**
 * Hough vote for dot centers with a known radius on the overlap count image. Each unmasked pixel with a gradient
 * votes, with weight |∇D|, at the point r along the gradient (D rises into a dot, so the gradient points to its
 * center). Across one dot edge |∇D| integrates to about 1 per unit of arc, so a fully visible dot collects about
 * 2πr; a peak's mass divided by that is the fraction of its circumference seen.
 *
 * @param {Float32Array} D  overlap count, NaN off the color line
 * @param {Uint8Array} weight  1 where the fit may look
 * @param {number} width
 * @param {number} height
 * @param {number} r  px
 * @param {ReturnType<typeof houghGradient>} [grad]  houghGradient(D, weight, width, height), for a scan over radii
 * @returns {{x: number, y: number, arc: number}[]}  centers in px, strongest first
 */
export function houghCenters(D, weight, width, height, r, grad = houghGradient(D, weight, width, height)) {
    const n = width * height;
    const acc = new Float32Array(n);
    for (let k = 0; k < grad.p.length; k++) {
        const p = grad.p[k];
        const g = grad.g[k];
        const x = p % width;
        const y = (p - x) / width;
        // vote in pixel-index coordinates (center of pixel i is i + 0.5), bilinear
        const fx = x + r * grad.ux[k];
        const fy = y + r * grad.uy[k];
        const ix = Math.floor(fx);
        const iy = Math.floor(fy);
        const tx = fx - ix;
        const ty = fy - iy;
        for (const [ox, oy, w] of [[0, 0, (1 - tx) * (1 - ty)], [1, 0, tx * (1 - ty)], [0, 1, (1 - tx) * ty], [1, 1, tx * ty]]) {
            const xx = ix + ox;
            const yy = iy + oy;
            if (xx >= 0 && yy >= 0 && xx < width && yy < height)
                acc[yy * width + xx] += g * w;
        }
    }
    const smooth = blurPlane(acc, width, height, HOUGH_SMOOTH);
    const nms = Math.max(2, HOUGH_NMS_RADII * r);
    const pr = Math.ceil(HOUGH_PEAK_RADIUS);
    const minMass = HOUGH_MIN_ARC * 2 * Math.PI * r;
    const peaks = [];
    for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
            const p = y * width + x;
            const v = smooth[p];
            if (v <= 0 || v < smooth[p - 1] || v < smooth[p + 1] || v < smooth[p - width] || v < smooth[p + width])
                continue;
            let mass = 0;
            let sx = 0;
            let sy = 0;
            for (let dy = -pr; dy <= pr; dy++) {
                for (let dx = -pr; dx <= pr; dx++) {
                    const xx = x + dx;
                    const yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= width || yy >= height || dx * dx + dy * dy > HOUGH_PEAK_RADIUS ** 2)
                        continue;
                    const a = acc[yy * width + xx];
                    mass += a;
                    sx += a * (xx + 0.5);
                    sy += a * (yy + 0.5);
                }
            }
            if (mass >= minMass)
                peaks.push({ x: sx / mass, y: sy / mass, mass, v });
        }
    }
    peaks.sort((a, b) => b.v - a.v);
    const kept = suppressNear(peaks, nms, width);
    return kept.map(k => ({ x: k.x, y: k.y, arc: k.mass / (2 * Math.PI * r) }));
}

/**
 * Non-maximum suppression: of the peaks, in the order given, each is kept unless one kept before it lies closer than
 * `nms`.
 *
 * The kept peaks are held in a grid, so a peak is tested only against those of its own cell and the eight around it,
 * the only ones that can be that close: the same answers as testing it against every kept peak, O(n²), which took
 * 8 s over the test images. The cells are NMS_CELL × nms wide, a little more than the distance, so that rounding in
 * the division can't put two peaks closer than nms two cells apart.
 *
 * @param {{x: number, y: number}[]} peaks  px, inside the image, strongest first
 * @param {number} nms  px
 * @param {number} width  px, the image's
 * @returns {{x: number, y: number}[]}  the peaks kept (the objects given), in order
 */
export function suppressNear(peaks, nms, width) {
    const size = NMS_CELL * nms;
    const cols = Math.floor(width / size) + 1;
    const cells = new Map();
    const kept = [];
    for (const pk of peaks) {
        const cx = Math.floor(pk.x / size);
        const cy = Math.floor(pk.y / size);
        let clear = true;
        for (let dy = -1; dy <= 1 && clear; dy++) {
            for (let dx = -1; dx <= 1 && clear; dx++) {
                // (beyond the grid's sides there is no cell: the key would be one of another row)
                if (cx + dx < 0 || cx + dx >= cols)
                    continue;
                for (const k of cells.get((cy + dy) * cols + cx + dx) ?? []) {
                    if (!(Math.hypot(k.x - pk.x, k.y - pk.y) >= nms)) {
                        clear = false;
                        break;
                    }
                }
            }
        }
        if (!clear)
            continue;
        kept.push(pk);
        const key = cy * cols + cx;
        if (cells.has(key))
            cells.get(key).push(pk);
        else
            cells.set(key, [pk]);
    }
    return kept;
}

/**
 * Candidate centers for outline-only dots: a matched filter on the overlap count. A ring is too thin for the
 * gradient vote (the Sobel kernel spans both of its edges, which cancel), so each center is scored by the mean
 * count on the circle at the ring's mid-radius, sampled at RING_SAMPLES points: about 1 where a whole ring is seen,
 * the fraction seen where part of it is hidden. Masked samples count as 0. O(pixels · RING_SAMPLES).
 *
 * @param {Float32Array} D  ring count (NaN where unknown)
 * @param {Uint8Array} weight  1 where the fit may look
 * @param {number} width
 * @param {number} height
 * @param {number} r  px, the ring's outer radius
 * @param {number} inner  the ring's inner radius over r
 * @param {number} [minArc]  the mean count a center needs
 * @returns {{x: number, y: number, arc: number}[]}  centers in px, strongest first; arc: the mean count
 */
export function ringCenters(D, weight, width, height, r, inner, minArc = RING_MIN_ARC) {
    const rm = r * (1 + inner) / 2;
    const offX = new Float64Array(RING_SAMPLES);
    const offY = new Float64Array(RING_SAMPLES);
    for (let k = 0; k < RING_SAMPLES; k++) {
        const a = 2 * Math.PI * k / RING_SAMPLES;
        offX[k] = rm * Math.cos(a);
        offY[k] = rm * Math.sin(a);
    }
    // one corner of a bilinear sample: w · D at pixel (xx, yy), 0 off the image or where masked
    const tap = (xx, yy, w) => {
        if (xx < 0 || yy < 0 || xx >= width || yy >= height)
            return 0;
        const q = yy * width + xx;
        return weight[q] && !Number.isNaN(D[q]) ? w * D[q] : 0;
    };
    // Bilinear sample of D at (x, y) in px. This runs RING_SAMPLES times per pixel of the image, so it must not
    // allocate: building the four corners as arrays made it the largest single cost of a ring fit.
    const at = (x, y) => {
        const fx = x - 0.5;
        const fy = y - 0.5;
        const ix = Math.floor(fx);
        const iy = Math.floor(fy);
        const tx = fx - ix;
        const ty = fy - iy;
        return tap(ix, iy, (1 - tx) * (1 - ty)) + tap(ix + 1, iy, tx * (1 - ty)) + tap(ix, iy + 1, (1 - tx) * ty)
            + tap(ix + 1, iy + 1, tx * ty);
    };
    const score = new Float32Array(width * height);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            let s = 0;
            for (let k = 0; k < RING_SAMPLES; k++)
                s += at(x + 0.5 + offX[k], y + 0.5 + offY[k]);
            score[y * width + x] = s / RING_SAMPLES;
        }
    }
    const nms = Math.max(2, HOUGH_NMS_RADII * r);
    const peaks = [];
    for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
            const p = y * width + x;
            const v = score[p];
            if (v < minArc || v < score[p - 1] || v < score[p + 1] || v < score[p - width] || v < score[p + width])
                continue;
            // subpixel: score-weighted centroid of the 3 × 3 neighborhood above its smallest value
            let low = Infinity;
            for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++)
                    low = Math.min(low, score[p + dy * width + dx]);
            }
            let sw = 0;
            let sx = 0;
            let sy = 0;
            for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                    const w = score[p + dy * width + dx] - low;
                    sw += w;
                    sx += w * (x + dx + 0.5);
                    sy += w * (y + dy + 0.5);
                }
            }
            peaks.push(sw > 0 ? { x: sx / sw, y: sy / sw, v } : { x: x + 0.5, y: y + 0.5, v });
        }
    }
    peaks.sort((a, b) => b.v - a.v);
    const kept = suppressNear(peaks, nms, width);
    return kept.map(k => ({ x: k.x, y: k.y, arc: k.v }));
}

function blurPlane(src, width, height, sigma) {
    const k = gaussianKernel(sigma);
    const h = (k.length - 1) / 2;
    const tmp = new Float32Array(src.length);
    const out = new Float32Array(src.length);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            let s = 0;
            for (let i = -h; i <= h; i++)
                s += k[i + h] * src[y * width + Math.min(width - 1, Math.max(0, x + i))];
            tmp[y * width + x] = s;
        }
    }
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            let s = 0;
            for (let i = -h; i <= h; i++)
                s += k[i + h] * tmp[Math.min(height - 1, Math.max(0, y + i)) * width + x];
            out[y * width + x] = s;
        }
    }
    return out;
}

/**
 * What a fit is given (extract.js fitInput makes one from a family's estimate and mask).
 *
 * @typedef {object} FitInput
 * @property {import('./image.js').RgbaImage} image
 * @property {import('./render.js').DotStyle} style  render style with levels (from style.estimateStyle, overrides
 *   applied)
 * @property {{B: number[], u: number[]}} line  the family's color line
 * @property {Uint8Array} mask  1 = ignore
 * @property {Float32Array} [D]  the family's overlap count or coverage image: fitDots' first centers come from it
 * @property {Float32Array} [base]  t per pixel under the dots, for outlined dots (style.layered: outline.js)
 * @property {Uint8Array} [fillPix]  1 where a pixel is one of the dots' fill colors, for outlined dots of a few
 *   fills: patches of it no dot covers are tried as dots
 * @property {Float32Array} [imgT]  the image's values to compare, if not its projection on the line (opaque
 *   families: coverage against the local background, in color units)
 * @property {{x: number, y: number}[]} [seeds]  px, centers to try first besides Hough's (fitDots)
 */

/**
 * A fitted dot, as assessed (createFit's assess).
 *
 * @typedef {object} FittedDot
 * @property {number} x  px
 * @property {number} y  px
 * @property {number} seX  px, the position's standard error from the loss's curvature (Infinity when flat)
 * @property {number} seY  px
 * @property {number} margin  what removing the dot would cost, in λ (the price of a dot)
 * @property {number} visible  0–1, the share of its disc that is not masked
 * @property {number} depth  the overlap count at its center, to a tenth
 * @property {string[]} flags  'weak' (margin under FLAG_MARGIN), 'hidden' (visible under FLAG_VISIBLE), 'deep'
 *   (deeper than the measured levels), 'close' (flagClose)
 * @property {number} [z]  outlined dots: the drawing order
 */

/**
 * @typedef {object} FitResult
 * @property {FittedDot[]} dots  sorted by x
 * @property {number} radius  px, refitted
 * @property {number} sigma  a robust standard deviation of the residual over the unmasked pixels inside dots, in
 *   t units (0–255 scale); NaN without any
 * @property {number} lambda  the price of a dot, in loss units
 * @property {number} loss  over the unmasked pixels, without the dots' price
 * @property {number} rounds
 * @property {object[]} log  one entry per stage ({ stage, … }: 'candidates', 'round', 'radius', 'coincident merges'
 *   (plain opaque dots), 'assess', and 'doubled' or 'coincident' before a fit made again at a larger radius), with
 *   counts and times
 * @property {number} ms  the fit's time, refits included
 * @property {{dots: number, close: number, coincident: number}} pairs  before the coincident merges: the dots, those
 *   flagged close, and pairs within COINCIDENT_RADII · r
 */

/**
 * @typedef {object} FitStep
 * @property {'candidates'|'sweep'|'birth'|'round'} kind
 * @property {{id: number, x: number, y: number}[]} dots  px, all of them after the step; ids last while a dot does
 * @property {{id: number, x: number, y: number}} [site]  a birth's: the new dot's id and where it was tried (px)
 */

/**
 * A fit in progress: the image along the color line, the weights, the incremental model, and the dots.
 *
 * @param {FitInput} input
 * @param {{fewerDoubles?: boolean, onStep?: function(FitStep): void}} [opts]  fitDots'
 * @returns {object}  the fit's state and steps: style (live: the radius is refitted), lambda, weight and imgT (per
 *   pixel); add, remove, refineAll, refineDot, pin, tether, births, splits, deaths, merges, fitFills, refitRadius, ringless, bestZ;
 *   totalLoss, assess, birthFailures, modelImage, dots, ids, position, near, step. Each is documented where it is defined.
 */
export function createFit(input, opts = {}) {
    const { image, line, mask } = input;
    const { width, height } = image;
    const n = width * height;
    const { B, u } = line;
    const imgT = input.imgT ? Float32Array.from(input.imgT) : new Float32Array(n);
    const weight = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
        if (!input.imgT)
            imgT[p] = (B[0] - image.data[4 * p]) * u[0] + (B[1] - image.data[4 * p + 1]) * u[1] + (B[2] - image.data[4 * p + 2]) * u[2];
        weight[p] = mask[p] ? 0 : 1;
    }
    const background = solidImage(width, height, B);
    let style = input.style;
    const lambda = DOT_COST_PIXELS * huber(DOT_COST_STEP);
    // the fit renders along the color line only (one value per pixel); modelImage() renders RGB for display
    // (a fill in the page's color is fitted as its outline: style.fitColor)
    const lineStyle = st => ({ ...st, color: st.fitColor ?? st.color, project: line });
    // outlined dots (style.layered): an ordered model over the per-pixel base input.base, in t units
    const makeModel = st => (st.layered
        ? createOutlineModel(input.base, width, height, { radius: st.radius, ring: st.ring, fillAlpha: st.layered.fillAlpha, ringT: st.layered.ringT, blur: st.blur })
        : createDotModel(background, lineStyle(st)));
    let model = makeModel(style);
    const opaque = style.alpha >= 1;
    const minVisible = opaque ? MIN_VISIBLE_OPAQUE : (style.layered ? MIN_VISIBLE_OUTLINE : 0);
    const fitColor = style.fitColor ?? style.color;
    const fillT = FILL_LEVEL * colorDistance(B, fitColor);
    const pos = new Map(); // id → { x, y }
    // every sweep and birth as it happens, with the dots' ids so a tool can follow each dot (tools/fit-movie.mjs);
    // nothing is copied without opts.onStep
    const onStep = opts.onStep;
    const step = (kind, site) => onStep({ kind, site, dots: [...pos].map(([id, p]) => ({ id, x: p.x, y: p.y })) });
    const shownT = new Float32Array(n).fill(NaN); // the transmittance each pixel shows, once read (imageT)
    const pinned = new Set(); // ids placed by hand: refinement leaves them where they are
    const tethers = new Map(); // id → { x, y, reach }: a dot put by hand that refinement keeps within reach (px) of there

    function modelT(p) {
        return model.image.data[p];
    }

    function loss(rect) {
        const [x0, y0, x1, y1] = rect;
        let s = 0;
        for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++) {
                const p = y * width + x;
                if (weight[p])
                    s += huber(imgT[p] - modelT(p));
            }
        }
        return s;
    }

    const union = (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])];
    const clampX = x => Math.min(width + style.radius / 2, Math.max(-style.radius / 2, x));
    const clampY = y => Math.min(height + style.radius / 2, Math.max(-style.radius / 2, y));

    // z: drawing order, for outlined dots only (default: on top)
    function add(x, y, z) {
        const id = model.add(x, y, z);
        pos.set(id, { x, y });
        return id;
    }

    function remove(id) {
        model.remove(id);
        pos.delete(id);
    }

    // move if it lowers the loss; returns whether it moved
    function tryMove(id, x, y) {
        const p = pos.get(id);
        x = clampX(x);
        y = clampY(y);
        const foot = union(model.footprint(p.x, p.y), model.footprint(x, y));
        const rect = union(model.influenceRect(p.x, p.y), model.influenceRect(x, y));
        const before = loss(rect);
        const snap = model.snapshot(foot);
        model.move(id, x, y);
        if (loss(rect) < before - 1e-9) {
            pos.set(id, { x, y });
            return true;
        }
        model.restore(snap);
        return false;
    }

    // loss over a dot's patch without it, the dot left in place (a snapshot undoes the removal)
    function lossWithout(id) {
        const p = pos.get(id);
        const rect = model.influenceRect(p.x, p.y);
        const snap = model.snapshot(model.footprint(p.x, p.y));
        model.remove(id);
        const without = loss(rect);
        model.restore(snap);
        return { without, withDot: loss(rect) };
    }

    // compass search on one center, from COMPASS_STEPS[first], never farther than maxMove from where it started, nor
    // out of its tether's reach if it has one; returns the distance moved
    function refineDot(id, first = 0, maxMove = Infinity) {
        const start = { ...pos.get(id) };
        const tether = tethers.get(id);
        for (const step of COMPASS_STEPS.slice(first)) {
            let improved = true;
            while (improved) {
                improved = false;
                const { x, y } = pos.get(id);
                for (const [dx, dy] of [[step, 0], [-step, 0], [0, step], [0, -step]]) {
                    if (Math.hypot(x + dx - start.x, y + dy - start.y) > maxMove)
                        continue;
                    if (tether && Math.hypot(x + dx - tether.x, y + dy - tether.y) > tether.reach)
                        continue;
                    if (tryMove(id, x + dx, y + dy)) {
                        improved = true;
                        break;
                    }
                }
            }
        }
        const end = pos.get(id);
        return Math.hypot(end.x - start.x, end.y - start.y);
    }

    // Sweeps over the active dots: all at first, then only those that moved or have a neighbor that moved
    // (a dot's best position depends only on the dots overlapping it). Later sweeps start at a smaller step.
    function refineAll(ids = [...pos.keys()]) {
        let active = new Set(ids);
        for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
            const moved = [];
            for (const id of active) {
                if (pos.has(id) && !pinned.has(id) && refineDot(id, sweep === 0 ? FIRST_SWEEP_STEP : RESWEEP_FIRST_STEP) >= CONVERGED_MOVE)
                    moved.push(pos.get(id));
            }
            if (onStep)
                step('sweep');
            if (!moved.length)
                return sweep + 1;
            active = new Set();
            for (const [id, p] of pos) {
                if (moved.some(m => Math.hypot(m.x - p.x, m.y - p.y) <= NEIGHBOR_RADII * style.radius))
                    active.add(id);
            }
        }
        return MAX_SWEEPS;
    }

    // share of the dot's disc the fit can see (unmasked)
    function visibleFraction(x, y) {
        const r = style.radius;
        let inDisc = 0;
        let seen = 0;
        for (let yy = Math.max(0, Math.floor(y - r)); yy < Math.min(height, Math.ceil(y + r)); yy++) {
            for (let xx = Math.max(0, Math.floor(x - r)); xx < Math.min(width, Math.ceil(x + r)); xx++) {
                if ((xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= r * r) {
                    inDisc++;
                    seen += weight[yy * width + xx];
                }
            }
        }
        return inDisc ? seen / inDisc : 0;
    }

    // opaque dots only: is the visible interior mostly the dot's color? (true when too little of it is visible)
    function filled(x, y) {
        if (!opaque)
            return true;
        const rf = FILL_RADII * style.radius;
        let seen = 0;
        let on = 0;
        for (let yy = Math.max(0, Math.floor(y - rf)); yy < Math.min(height, Math.ceil(y + rf)); yy++) {
            for (let xx = Math.max(0, Math.floor(x - rf)); xx < Math.min(width, Math.ceil(x + rf)); xx++) {
                if ((xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 > rf * rf)
                    continue;
                const p = yy * width + xx;
                if (!weight[p])
                    continue;
                seen++;
                if (imgT[p] >= fillT)
                    on++;
            }
        }
        return seen < FILL_MIN_SEEN || on >= MIN_FILL_OPAQUE * seen;
    }

    function near(x, y, d) {
        return [...pos].filter(([, p]) => Math.hypot(p.x - x, p.y - y) <= d).map(([id]) => id);
    }

    // The price of dot `id` where it stands, without the dots in `skip`: λ, and with fewerDoubles more by the share
    // of its disc it shares with the nearest other (DOUBLE_PRICE). O(dots).
    const doublePrice = opts.fewerDoubles ? DOUBLE_PRICE : 0;
    function price(id, skip = null) {
        if (!doublePrice)
            return lambda;
        const p = pos.get(id);
        let share = 0;
        for (const o of near(p.x, p.y, 2 * style.radius)) {
            if (o !== id && !skip?.has(o))
                share = Math.max(share, discOverlap(Math.hypot(pos.get(o).x - p.x, pos.get(o).y - p.y) / style.radius));
        }
        return lambda * (1 + doublePrice * share);
    }
    const prices = ids => ids.reduce((s, id) => s + price(id), 0);
    // the dots within reach of an overlap with a dot at (x, y), but `id`
    const overlapping = (x, y, id) => (doublePrice ? near(x, y, 2 * style.radius).filter(o => o !== id) : []);
    // what removing dot `id` saves in prices: its own, and what its neighbors' fall by
    function removalPrice(id) {
        if (!doublePrice)
            return lambda;
        const p = pos.get(id);
        const skip = new Set([id]);
        return overlapping(p.x, p.y, id).reduce((s, o) => s + price(o) - price(o, skip), price(id));
    }

    // ΔL of removing a dot (positive: the dot explains that much)
    function removalGain(id) {
        const { without, withDot } = lossWithout(id);
        return without - withDot;
    }

    // outlined dots that hide what is under them: whether another lies over this one at the same place (HIDING_ALPHA)
    function hiddenUnder(id) {
        if (!style.layered || style.layered.fillAlpha < HIDING_ALPHA || style.ring.alpha < HIDING_ALPHA)
            return false;
        const p = pos.get(id);
        return near(p.x, p.y, COINCIDENT_RADII * style.radius).some(o => model.zOf(o) > model.zOf(id));
    }

    // dots whose removal costs less than λ go, and dots too hidden to report
    function deaths() {
        let removed = 0;
        for (const id of [...pos.keys()]) {
            const p = pos.get(id);
            if (visibleFraction(p.x, p.y) < minVisible || !filled(p.x, p.y) || hiddenUnder(id) || removalGain(id) < removalPrice(id)) {
                remove(id);
                removed++;
            }
        }
        return removed;
    }

    // pairs closer than MERGE_RADII·r tried as one dot
    function merges() {
        let merged = 0;
        const ids = [...pos.keys()];
        for (let i = 0; i < ids.length; i++) {
            for (let j = i + 1; j < ids.length; j++) {
                const a = pos.get(ids[i]);
                const b = pos.get(ids[j]);
                if (!a || !b || Math.hypot(a.x - b.x, a.y - b.y) >= MERGE_RADII * style.radius)
                    continue;
                const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
                // the merged dot can wander a few px while refining: cover that in the snapshot and the score
                const grow = r => [Math.max(0, r[0] - 3), Math.max(0, r[1] - 3), Math.min(width, r[2] + 3), Math.min(height, r[3] + 3)];
                const foot = grow(union(model.footprint(a.x, a.y), model.footprint(b.x, b.y)));
                const rect = grow(union(model.influenceRect(a.x, a.y), model.influenceRect(b.x, b.y)));
                // the prices of the pair and of the dots overlapping either (only they change)
                const others = [...new Set([...overlapping(a.x, a.y, ids[i]), ...overlapping(b.x, b.y, ids[j])])].filter(o => o !== ids[i] && o !== ids[j]);
                const before = loss(rect) + (doublePrice ? prices([ids[i], ids[j], ...others]) : 2 * lambda);
                const snap = model.snapshot(foot);
                const posA = pos.get(ids[i]);
                const posB = pos.get(ids[j]);
                model.remove(ids[i]);
                model.remove(ids[j]);
                pos.delete(ids[i]);
                pos.delete(ids[j]);
                const m = add(mid.x, mid.y);
                refineDot(m);
                const pm = pos.get(m);
                const inside = pm.x - style.radius >= foot[0] && pm.y - style.radius >= foot[1] && pm.x + style.radius < foot[2] && pm.y + style.radius < foot[3];
                if (inside && loss(rect) + (doublePrice ? prices([m, ...others]) : lambda) < before) {
                    merged++;
                    continue;
                }
                model.restore(snap);
                pos.delete(m);
                pos.set(ids[i], posA);
                pos.set(ids[j], posB);
            }
        }
        return merged;
    }

    // plain opaque dots within MERGE_OPAQUE_RADII · r of another, merged when one dot fits their patch worse by less
    // than MERGE_OPAQUE_MEDIANS times the median dot's loss (the midpoint, refined within that distance); dots placed
    // by hand are left alone. Returns how many pairs were merged.
    function mergeCoincident() {
        let merged = 0;
        const med = upperMedian([...pos.keys()].map(id => loss(model.influenceRect(pos.get(id).x, pos.get(id).y)))) ?? 0;
        for (const id of [...pos.keys()]) {
            const a = pos.get(id);
            if (!a || pinned.has(id))
                continue;
            const other = near(a.x, a.y, MERGE_OPAQUE_RADII * style.radius).find(o => o !== id && !pinned.has(o));
            if (other === undefined)
                continue;
            const b = pos.get(other);
            const grow = r => [Math.max(0, r[0] - 3), Math.max(0, r[1] - 3), Math.min(width, r[2] + 3), Math.min(height, r[3] + 3)];
            const foot = grow(union(model.footprint(a.x, a.y), model.footprint(b.x, b.y)));
            const rect = grow(union(model.influenceRect(a.x, a.y), model.influenceRect(b.x, b.y)));
            const before = loss(rect);
            const snap = model.snapshot(foot);
            remove(id);
            remove(other);
            const m = add((a.x + b.x) / 2, (a.y + b.y) / 2);
            refineDot(m, 0, MERGE_OPAQUE_RADII * style.radius);
            if (loss(rect) - before < MERGE_OPAQUE_MEDIANS * med) {
                merged++;
                continue;
            }
            model.restore(snap);
            pos.delete(m);
            pos.set(id, a);
            pos.set(other, b);
        }
        return merged;
    }

    // Opaque dots of one color hide the edges between them, so a cluster can be covered by fewer dots than it has, each
    // stretched over two (bench2 solid-opaque: 180 dots with data loss 89 700, where the truth's 204 give 8 800). Their
    // union then matches the image to a few pixels, and births, which look for missing ink, find no site. A split
    // replaces a poorly fitting dot by two, SPLIT_OFFSET_RADII either side of it in one of SPLIT_DIRECTIONS, lets the
    // neighbors re-settle as a birth does, and keeps the best variant if the neighborhood's loss falls by more than λ.
    // Translucent families don't need it: a dot standing in for two leaves a missing level, which births see.
    function splits(tabu) {
        if (!opaque)
            return 0;
        const r = style.radius;
        const slack = BIRTH_NEIGHBOR_MOVE_RADII * r;
        const grow = ([x0, y0, x1, y1], d) => [Math.max(0, x0 - d), Math.max(0, y0 - d), Math.min(width, x1 + d), Math.min(height, y1 + d)];
        let made = 0;
        const patches = [...pos.keys()].map(id => ({ id, l: loss(model.influenceRect(pos.get(id).x, pos.get(id).y)) }));
        const minLoss = Math.max(SPLIT_MIN_LOSS_LAMBDAS * lambda, SPLIT_MIN_LOSS_MEDIANS * (upperMedian(patches.map(c => c.l)) ?? 0));
        const candidates = patches.filter(c => c.l > minLoss).sort((a, b) => b.l - a.l);
        for (const { id } of candidates) {
            const p0 = pos.get(id);
            if (!p0 || tabu.some(t => Math.hypot(t.x - p0.x, t.y - p0.y) < SPLIT_TABU_RADII * r))
                continue;
            const neighbors = near(p0.x, p0.y, NEIGHBOR_RADII * r).filter(nid => nid !== id);
            let foot = model.footprint(p0.x, p0.y);
            for (const nid of neighbors) {
                const q0 = pos.get(nid);
                foot = union(foot, model.footprint(q0.x, q0.y));
            }
            foot = grow(foot, Math.ceil(SPLIT_OFFSET_RADII * r + slack + COMPASS_STEPS[0] + 1));
            const scoreRect = grow(foot, Math.ceil(style.blur ? 3 * style.blur + 1 : 0));
            const before = loss(scoreRect);
            const priced = doublePrice ? prices([id, ...neighbors]) : 0;
            const snap = model.snapshot(foot);
            const saved = [[id, p0], ...neighbors.map(nid => [nid, pos.get(nid)])];
            const undo = () => {
                model.restore(snap);
                for (const [nid] of saved)
                    pos.delete(nid);
                for (const k of [...pos.keys()]) {
                    if (k > lastId)
                        pos.delete(k);
                }
                for (const [nid, q] of saved)
                    pos.set(nid, q);
            };
            const lastId = Math.max(...pos.keys());
            let best = null;
            for (let k = 0; k < SPLIT_DIRECTIONS; k++) {
                const a = Math.PI * k / SPLIT_DIRECTIONS;
                const dx = SPLIT_OFFSET_RADII * r * Math.cos(a);
                const dy = SPLIT_OFFSET_RADII * r * Math.sin(a);
                remove(id);
                const ids = [add(p0.x + dx, p0.y + dy), add(p0.x - dx, p0.y - dy)];
                for (const nid of ids)
                    refineDot(nid, RESWEEP_FIRST_STEP, slack);
                for (const nid of neighbors)
                    refineDot(nid, RESWEEP_FIRST_STEP, slack);
                const gain = before - loss(scoreRect);
                // each half must pay for itself, as deaths require: otherwise the "split" only moved the dot (Laser: a
                // dot half under a bar split into one dot and one on the bar, and a later death took the real one)
                const cost = doublePrice ? prices([...ids, ...neighbors]) - priced : lambda;
                const ok = gain > cost && ids.every(nid => visibleFraction(pos.get(nid).x, pos.get(nid).y) >= minVisible
                    && filled(pos.get(nid).x, pos.get(nid).y) && removalGain(nid) > removalPrice(nid));
                if (ok && (!best || gain > best.gain))
                    best = { k, gain };
                undo();
            }
            if (!best) {
                tabu.push({ x: p0.x, y: p0.y });
                continue;
            }
            // redo the best variant (the trials were undone so that each started from the same neighborhood)
            const a = Math.PI * best.k / SPLIT_DIRECTIONS;
            const dx = SPLIT_OFFSET_RADII * r * Math.cos(a);
            const dy = SPLIT_OFFSET_RADII * r * Math.sin(a);
            remove(id);
            const ids = [add(p0.x + dx, p0.y + dy), add(p0.x - dx, p0.y - dy)];
            for (const nid of ids)
                refineDot(nid, RESWEEP_FIRST_STEP, slack);
            for (const nid of neighbors)
                refineDot(nid, RESWEEP_FIRST_STEP, slack);
            made++;
        }
        return made;
    }

    const grow = ([x0, y0, x1, y1], d) => [Math.max(0, x0 - d), Math.max(0, y0 - d), Math.min(width, x1 + d), Math.min(height, y1 + d)];

    // The ink an opaque dot's interior lacks: Σ (1 − t / t_dot) over its unmasked pixels within RELOCATE_INSET of the
    // rim whose t is short of the dot's, in px. Near 0 for a dot where the image has one.
    const fullT = colorDistance(B, fitColor);
    function deficit(x, y) {
        const rr = style.radius - RELOCATE_INSET;
        let s = 0;
        for (let yy = Math.max(0, Math.floor(y - rr)); yy < Math.min(height, Math.ceil(y + rr)); yy++) {
            for (let xx = Math.max(0, Math.floor(x - rr)); xx < Math.min(width, Math.ceil(x + rr)); xx++) {
                const p = yy * width + xx;
                if (weight[p] && (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= rr * rr)
                    s += Math.max(0, 1 - imgT[p] / fullT);
            }
        }
        return s;
    }

    // Opaque dots of one color show only their union's outline, so a dot can settle between two places, covering
    // part of each and some page between them, where every compass step makes the union's fit worse (gg-overlap: 4
    // dots 4–6 px from their truth, the page showing inside them). Such a dot, the page showing in its interior
    // (deficit), is taken out and tried at every place on a grid within RELOCATE_REACH_RADII · r, the best put in
    // and refined with its neighbors as a birth is, and kept if the neighborhood's objective falls and it passes
    // what a birth must. The tabu is kept across rounds, as splits'. O(candidates · (reach / grid)² · (reach + r)²).
    function relocations(tabu) {
        if (!opaque || style.layered)
            return 0;
        const r = style.radius;
        const slack = BIRTH_NEIGHBOR_MOVE_RADII * r;
        const reach = RELOCATE_REACH_RADII * r;
        const ids = [...pos.keys()].filter(id => !pinned.has(id) && !tethers.has(id));
        const deficits = ids.map(id => ({ id, v: deficit(pos.get(id).x, pos.get(id).y) }));
        const min = Math.max(RELOCATE_MIN_DEFICIT, RELOCATE_MIN_MEDIANS * (upperMedian(deficits.map(d => d.v)) ?? 0));
        const candidates = deficits.filter(d => d.v > min).sort((a, b) => b.v - a.v).slice(0, RELOCATE_MAX_PER_ROUND);
        const step = RELOCATE_GRID_RADII * r;
        const offsets = [];
        for (let dy = -reach; dy <= reach; dy += step) {
            for (let dx = -reach; dx <= reach; dx += step) {
                if (Math.hypot(dx, dy) <= reach)
                    offsets.push([dx, dy]);
            }
        }
        let moved = 0;
        for (const { id } of candidates) {
            const p0 = pos.get(id);
            if (!p0 || tabu.some(t => Math.hypot(t.x - p0.x, t.y - p0.y) < SPLIT_TABU_RADII * r))
                continue;
            // the dots overlapping it where it stands or anywhere it may go
            const neighbors = near(p0.x, p0.y, reach + NEIGHBOR_RADII * r).filter(nid => nid !== id);
            let foot = grow(model.footprint(p0.x, p0.y), Math.ceil(reach + slack + COMPASS_STEPS[0] + 1));
            for (const nid of neighbors)
                foot = union(foot, grow(model.footprint(pos.get(nid).x, pos.get(nid).y), Math.ceil(slack + COMPASS_STEPS[0] + 1)));
            const scoreRect = grow(foot, Math.ceil(style.blur ? 3 * style.blur + 1 : 0));
            const before = loss(scoreRect) + (doublePrice ? prices([id, ...neighbors]) : 0);
            const snap = model.snapshot(foot);
            const saved = [[id, p0], ...neighbors.map(nid => [nid, pos.get(nid)])];
            const lastId = Math.max(...pos.keys());
            // the places, scored over what they can change (the rest of scoreRect is the same for each)
            const searchRect = grow(model.influenceRect(p0.x, p0.y), Math.ceil(reach));
            remove(id);
            let best = null;
            for (const [dx, dy] of offsets) {
                const tid = add(p0.x + dx, p0.y + dy);
                const l = loss(searchRect);
                remove(tid);
                if (!best || l < best.l)
                    best = { l, x: p0.x + dx, y: p0.y + dy };
            }
            let kept = false;
            if (Math.hypot(best.x - p0.x, best.y - p0.y) >= RELOCATE_MIN_MOVE) {
                const nid = add(best.x, best.y);
                refineDot(nid, RESWEEP_FIRST_STEP, slack);
                for (const q of neighbors)
                    refineDot(q, RESWEEP_FIRST_STEP, slack);
                refineDot(nid, RESWEEP_FIRST_STEP, slack);
                const at = pos.get(nid);
                const after = loss(scoreRect) + (doublePrice ? prices([nid, ...neighbors]) : 0);
                kept = after < before && visibleFraction(at.x, at.y) >= minVisible && filled(at.x, at.y) && removalGain(nid) > removalPrice(nid);
            }
            if (kept) {
                moved++;
                forgetTabu(tabu, scoreRect);
                continue;
            }
            model.restore(snap);
            for (const k of [...pos.keys()]) {
                if (k > lastId)
                    pos.delete(k);
            }
            for (const [nid, q] of saved)
                pos.set(nid, q);
            tabu.push({ x: p0.x, y: p0.y });
        }
        return moved;
    }

    // Add a dot at (x, y), refine it, let its neighbors re-settle, and keep it if the neighborhood's loss falls by
    // more than λ; otherwise restore the neighborhood. Returns the rectangle scored when kept, else null.
    function tryBirth(x, y, z) {
        const r = style.radius;
        const slack = BIRTH_NEIGHBOR_MOVE_RADII * r;
        const neighbors = near(x, y, NEIGHBOR_RADII * r);
        let foot = model.footprint(x, y);
        for (const nid of neighbors) {
            const q0 = pos.get(nid);
            foot = union(foot, model.footprint(q0.x, q0.y));
        }
        foot = grow(foot, Math.ceil(slack + COMPASS_STEPS[0] + 1));
        const scoreRect = grow(foot, Math.ceil(style.blur ? 3 * style.blur + 1 : 0));
        const before = loss(scoreRect);
        const priced = doublePrice ? prices(neighbors) : 0;
        const snap = model.snapshot(foot);
        const saved = neighbors.map(nid => [nid, pos.get(nid)]);
        const id = add(x, y, z);
        refineDot(id, 0, slack + COMPASS_STEPS[0]);
        for (const nid of neighbors)
            refineDot(nid, RESWEEP_FIRST_STEP, slack);
        refineDot(id, RESWEEP_FIRST_STEP, slack);
        if (style.layered && fitFill(id))
            refineDot(id, RESWEEP_FIRST_STEP, slack);
        const born = pos.get(id);
        const cost = doublePrice ? prices([id, ...neighbors]) - priced : lambda;
        if (before - loss(scoreRect) > cost && visibleFraction(born.x, born.y) >= minVisible && filled(born.x, born.y)) {
            if (onStep)
                step('birth', { id, x, y });
            return scoreRect;
        }
        model.restore(snap);
        pos.delete(id);
        for (const [nid, p0] of saved)
            pos.set(nid, p0);
        birthFailures++;
        return null;
    }

    // the neighborhood changed: earlier failures in it may succeed now. Returns the sites forgotten.
    function forgetTabu(tabu, rect) {
        const forgotten = [];
        for (let i = tabu.length - 1; i >= 0; i--) {
            if (rect[0] <= tabu[i].x && tabu[i].x < rect[2] && rect[1] <= tabu[i].y && tabu[i].y < rect[3])
                forgotten.push(...tabu.splice(i, 1));
        }
        return forgotten;
    }

    // The drawing order for a new outlined dot at (x, y): each gap in its neighbors' order (below all, between two,
    // above all) is scored with the dot added as it stands, and the best is returned. O(k) renders of its patch for
    // k neighbors.
    function bestZ(x, y) {
        const zs = near(x, y, 2 * style.radius).map(id => model.zOf(id)).sort((a, b) => a - b);
        if (!zs.length)
            return undefined;
        const gaps = [zs[0] - 1, ...zs.slice(1).map((z, i) => (zs[i] + z) / 2), zs[zs.length - 1] + 1];
        const rect = model.influenceRect(x, y);
        const foot = model.footprint(x, y);
        let best = null;
        for (const z of gaps) {
            const snap = model.snapshot(foot);
            model.add(x, y, z);
            const L = loss(rect);
            model.restore(snap);
            if (!best || L < best.L)
                best = { z, L };
        }
        return best.z;
    }

    // An outlined dot's own fill value from the part of its interior it is on top of, where the image is
    // (1 − αf)·(what is under it) + αf·f: f = f0 + (t − t̂) / αf, the median over those pixels. Interior:
    // FILL_FIT_INSET px inside the fill, clear of every ring. Returns whether f changed.
    function fitFill(id) {
        const aF = style.layered.fillAlpha;
        // a hollow dot has no fill to read
        if (!aF)
            return false;
        const p = pos.get(id);
        const z = model.zOf(id);
        const f0 = model.fillOf(id);
        const rIn = model.fillRadius - FILL_FIT_INSET;
        const above = near(p.x, p.y, 2 * style.radius).filter(o => o !== id && model.zOf(o) > z).map(o => pos.get(o));
        const vals = [];
        for (let y = Math.max(0, Math.floor(p.y - rIn)); y < Math.min(height, Math.ceil(p.y + rIn)); y++) {
            for (let x = Math.max(0, Math.floor(p.x - rIn)); x < Math.min(width, Math.ceil(p.x + rIn)); x++) {
                const cx = x + 0.5;
                const cy = y + 0.5;
                const q = y * width + x;
                if (!weight[q] || (cx - p.x) ** 2 + (cy - p.y) ** 2 > rIn * rIn)
                    continue;
                if (above.some(o => Math.hypot(cx - o.x, cy - o.y) < style.radius + FILL_FIT_INSET))
                    continue;
                // the model's value here is (1 − αf)·under + αf·f0, so f moves it by αf·(f − f0); no division by
                // 1 − αf, which is 0 for opaque fills
                vals.push(f0 + (imgT[q] - modelT(q)) / aF);
            }
        }
        if (vals.length < FILL_FIT_MIN_PIXELS)
            return false;
        const f = upperMedian(vals);
        if (Math.abs(f - f0) < FILL_FIT_TOL)
            return false;
        model.setFill(id, f);
        return true;
    }

    function fitFills() {
        let changed = 0;
        for (const id of [...pos.keys()])
            changed += fitFill(id) ? 1 : 0;
        return changed;
    }

    // Births for outline-only dots (style.alpha 0 with a ring): a missing ring leaves nothing at its center for a
    // box to find, only its own arc in the residual, so candidates come from ringCenters on the residual counted
    // in rings, strongest first. O(pixels · RING_SAMPLES) per round.
    function ringBirths(tabu) {
        const one = model.valueOf(1 - style.ring.alpha);
        const Dres = new Float32Array(n);
        for (let p = 0; p < n; p++)
            Dres[p] = weight[p] ? Math.max(0, imgT[p] - modelT(p)) / one : NaN;
        let added = 0;
        for (const c of ringCenters(Dres, weight, width, height, style.radius, style.ring.inner).slice(0, MAX_BIRTHS_PER_ROUND)) {
            if (tabu.some(t => Math.hypot(t.x - c.x, t.y - c.y) < BIRTH_TABU_RADII * style.radius))
                continue;
            // outlined dots: a missing ring may lie anywhere in its neighbors' order
            const scoreRect = tryBirth(c.x, c.y, style.layered ? bestZ(c.x, c.y) : undefined);
            if (scoreRect) {
                added++;
                forgetTabu(tabu, scoreRect);
            }
            else {
                tabu.push({ x: c.x, y: c.y });
            }
        }
        // then the fill no dot covers, once the rings have been read (before them, its patches took the place of
        // births from rings: mitochondria 445 found, its gray lane 4 fewer)
        for (const c of input.fillPix ? fillPatches() : []) {
            if (tabu.some(t => Math.hypot(t.x - c.x, t.y - c.y) < BIRTH_TABU_RADII * style.radius))
                continue;
            const scoreRect = tryBirth(c.x, c.y, style.layered ? bestZ(c.x, c.y) : undefined);
            if (scoreRect) {
                added++;
                forgetTabu(tabu, scoreRect);
            }
            else {
                tabu.push({ x: c.x, y: c.y });
            }
        }
        return added;
    }

    // Patches of fill no dot covers (input.fillPix, unmasked, where the model's transmittance is still 1), each as
    // {x, y} at its deepest pixel, when thick and large enough (PATCH_MIN_DEPTH_RADII, PATCH_MIN_AREA_RADII2).
    // O(pixels).
    function fillPatches() {
        const free = new Uint8Array(n);
        for (let p = 0; p < n; p++)
            free[p] = input.fillPix[p] && weight[p] && model.transmittance[p] >= 1 ? 1 : 0;
        // city-block distance to the nearest pixel outside, in two passes
        const dist = new Float32Array(n);
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const p = y * width + x;
                if (free[p])
                    dist[p] = Math.min(x > 0 ? dist[p - 1] : 0, y > 0 ? dist[p - width] : 0) + 1;
            }
        }
        for (let y = height - 1; y >= 0; y--) {
            for (let x = width - 1; x >= 0; x--) {
                const p = y * width + x;
                if (free[p])
                    dist[p] = Math.min(dist[p], (x < width - 1 ? dist[p + 1] : 0) + 1, (y < height - 1 ? dist[p + width] : 0) + 1);
            }
        }
        const minDepth = PATCH_MIN_DEPTH_RADII * style.radius;
        const minArea = PATCH_MIN_AREA_RADII2 * style.radius * style.radius;
        const seen = new Uint8Array(n);
        const out = [];
        for (let p0 = 0; p0 < n; p0++) {
            if (!free[p0] || seen[p0])
                continue;
            const stack = [p0];
            seen[p0] = 1;
            let area = 0;
            let deepest = p0;
            while (stack.length) {
                const q = stack.pop();
                area++;
                if (dist[q] > dist[deepest])
                    deepest = q;
                const x = q % width;
                for (const nb of [x > 0 ? q - 1 : -1, x < width - 1 ? q + 1 : -1, q - width, q + width]) {
                    if (nb >= 0 && nb < n && free[nb] && !seen[nb]) {
                        seen[nb] = 1;
                        stack.push(nb);
                    }
                }
            }
            if (area >= minArea && dist[deepest] >= minDepth)
                out.push({ x: deepest % width + 0.5, y: Math.floor(deepest / width) + 0.5 });
        }
        return out;
    }

    // Missing dots, (t − t̂)/Δt on unmasked pixels with Δt what one more dot would add at the pixel's current depth,
    // averaged over boxes inscribed in a dot; the best box not near a failed site is tried as a new dot, kept if it
    // pays for itself. The residual and box-mean planes are updated only where an accepted birth changed the model.
    function births(tabu) {
        if (style.alpha === 0 && style.ring)
            return ringBirths(tabu);
        return birthsWithBox(tabu, BIRTH_BOX_RADII, BIRTH_MIN_SUPPORT) + birthsWithBox(tabu, BIRTH_WIDE_BOX_RADII, BIRTH_WIDE_MIN_SUPPORT);
    }

    function birthsWithBox(tabu, boxRadii, minSupport) {
        const h = Math.max(1, Math.round(boxRadii * style.radius));
        const q = 1 - style.alpha;
        const area = (2 * h + 1) ** 2;
        const R = new Float32Array(n);
        const S = new Uint8Array(n);
        const M = new Float32Array(n).fill(-Infinity);

        function fillResidual([x0, y0, x1, y1]) {
            for (let y = y0; y < y1; y++) {
                for (let x = x0; x < x1; x++) {
                    const p = y * width + x;
                    R[p] = 0;
                    S[p] = 0;
                    if (!weight[p])
                        continue;
                    const Tp = model.transmittance[p];
                    const dt = model.valueOf(Tp * q) - model.valueOf(Tp);
                    if (dt >= BIRTH_MIN_STEP) {
                        R[p] = (imgT[p] - modelT(p)) / dt;
                        S[p] = 1;
                    }
                }
            }
        }

        // box means for centers in the rectangle, from a local integral image
        function fillMeans([x0, y0, x1, y1]) {
            const cx0 = Math.max(h, x0);
            const cy0 = Math.max(h, y0);
            const cx1 = Math.min(width - h, x1);
            const cy1 = Math.min(height - h, y1);
            if (cx0 >= cx1 || cy0 >= cy1)
                return;
            const ix0 = cx0 - h;
            const iy0 = cy0 - h;
            const iw = cx1 + h - ix0 + 1;
            const ih = cy1 + h - iy0 + 1;
            const sumR = new Float64Array(iw * ih);
            const sumS = new Float64Array(iw * ih);
            for (let y = 1; y < ih; y++) {
                let rowR = 0;
                let rowS = 0;
                for (let x = 1; x < iw; x++) {
                    const p = (iy0 + y - 1) * width + ix0 + x - 1;
                    rowR += R[p];
                    rowS += S[p];
                    sumR[y * iw + x] = sumR[(y - 1) * iw + x] + rowR;
                    sumS[y * iw + x] = sumS[(y - 1) * iw + x] + rowS;
                }
            }
            const box = (A, x, y) => {
                const a = x - h - ix0;
                const b = y - h - iy0;
                const c = a + 2 * h + 1;
                const d = b + 2 * h + 1;
                return A[d * iw + c] - A[b * iw + c] - A[d * iw + a] + A[b * iw + a];
            };
            for (let y = cy0; y < cy1; y++) {
                for (let x = cx0; x < cx1; x++) {
                    const w = box(sumS, x, y);
                    const p = y * width + x;
                    M[p] = w >= minSupport * area ? box(sumR, x, y) / w : -Infinity;
                    if (M[p] >= BIRTH_MIN_LEVELS && !listed[p]) {
                        listed[p] = 1;
                        candidates.push(p);
                    }
                }
            }
        }

        // the centers whose mean has reached BIRTH_MIN_LEVELS (a mean changes only where fillMeans runs, so the best
        // is among them, without a scan of the image per attempt: on kite1's 2.8 Mpx, 6 of its 13 s)
        const candidates = [];
        const listed = new Uint8Array(n);
        // How many tabu sites each center is within BIRTH_TABU_RADII · r of. Kept per pixel because the scan for the
        // best center runs once per attempt: testing every candidate against every site there cost cells1 a third
        // of its fit.
        const tabuRadius = BIRTH_TABU_RADII * style.radius;
        const blocked = new Uint16Array(n);
        function block(site, by) {
            for (let y = Math.max(0, Math.floor(site.y - tabuRadius) - 1); y < Math.min(height, Math.ceil(site.y + tabuRadius) + 1); y++) {
                for (let x = Math.max(0, Math.floor(site.x - tabuRadius) - 1); x < Math.min(width, Math.ceil(site.x + tabuRadius) + 1); x++) {
                    if (Math.hypot(site.x - (x + 0.5), site.y - (y + 0.5)) < tabuRadius)
                        blocked[y * width + x] += by;
                }
            }
        }
        for (const site of tabu)
            block(site, 1);
        fillResidual([0, 0, width, height]);
        fillMeans([0, 0, width, height]);
        let added = 0;
        for (let attempt = 0; attempt < MAX_BIRTHS_PER_ROUND; attempt++) {
            // the largest mean, the first in pixel order among equals, not near a failed site
            let bestP = -1;
            for (const p of candidates) {
                const v = M[p];
                if (v < BIRTH_MIN_LEVELS || blocked[p] || (bestP >= 0 && (v < M[bestP] || (v === M[bestP] && p > bestP))))
                    continue;
                bestP = p;
            }
            if (bestP < 0)
                break;
            const site = { x: bestP % width + 0.5, y: Math.floor(bestP / width) + 0.5 };
            const scoreRect = tryBirth(site.x, site.y);
            if (scoreRect) {
                added++;
                fillResidual(scoreRect);
                fillMeans(grow(scoreRect, h));
                for (const t of forgetTabu(tabu, scoreRect))
                    block(t, -1);
            }
            else {
                tabu.push(site);
                block(site, 1);
            }
        }
        return added;
    }
    let birthFailures = 0;

    // golden-section search of the radius on the whole loss, dots fixed
    function refitRadius() {
        const r0 = style.radius;
        const dots = style.layered ? model.dots() : [...pos.values()];
        const evalR = r => {
            const m = makeModel({ ...style, radius: r });
            m.addAll(dots);
            const saved = model;
            model = m;
            const L = loss([0, 0, width, height]);
            model = saved;
            return L;
        };
        let lo = Math.max(0.5, r0 - RADIUS_SEARCH);
        let hi = r0 + RADIUS_SEARCH;
        const g = (Math.sqrt(5) - 1) / 2;
        let a = hi - g * (hi - lo);
        let b = lo + g * (hi - lo);
        let fa = evalR(a);
        let fb = evalR(b);
        while (hi - lo > RADIUS_TOL) {
            if (fa < fb) {
                hi = b;
                b = a;
                fb = fa;
                a = hi - g * (hi - lo);
                fa = evalR(a);
            }
            else {
                lo = a;
                a = b;
                fa = fb;
                b = lo + g * (hi - lo);
                fb = evalR(b);
            }
        }
        const r = (lo + hi) / 2;
        setStyle({ ...style, radius: r });
        return r;
    }

    function setStyle(s) {
        const dots = style.layered ? model.dots() : [...pos.values()];
        style = s;
        model = makeModel(style);
        shownT.fill(NaN);
        pos.clear();
        for (const d of dots) {
            const id = add(d.x, d.y, d.z);
            if (style.layered)
                model.setFill(id, d.f);
        }
    }

    function totalLoss() {
        return loss([0, 0, width, height]);
    }

    // The transmittance that renders to a value t, by the model's own values (valueOf falls as T rises).
    function transmittanceOf(t) {
        let lo = 0;
        let hi = 1;
        for (let k = 0; k < T_BISECTIONS; k++) {
            const mid = (lo + hi) / 2;
            if (model.valueOf(mid) > t)
                lo = mid;
            else
                hi = mid;
        }
        return (lo + hi) / 2;
    }

    // The transmittance a pixel of the fit's image shows; kept.
    function imageT(p) {
        if (Number.isNaN(shownT[p]))
            shownT[p] = transmittanceOf(imgT[p]);
        return shownT[p];
    }

    // The layers of the dots' color the model lacks at a pixel (fewer than none where it is too dark), a layer being
    // one dot's fill: log(T shown / T modeled) / log(1 − α). In layers, what lies under a dot and isn't in the model
    // counts the same inside it and around it, and drops out of their difference; in t it counts by what the model
    // lets through there. NaN where another layer would no longer show (BIRTH_MIN_STEP).
    function lacking(p) {
        const Tp = model.transmittance[p];
        if (!(model.valueOf(Tp * (1 - style.alpha)) - model.valueOf(Tp) >= BIRTH_MIN_STEP))
            return NaN;
        const layers = Math.log(Math.max(T_MIN, imageT(p)) / Math.max(T_MIN, Tp)) / Math.log(1 - style.alpha);
        return Math.min(LACKING_MAX, Math.max(-LACKING_MAX, layers));
    }

    const sectorOf = (x, y, i, j) => Math.min(RING_SECTORS - 1, Math.floor((Math.atan2(j + 0.5 - y, i + 0.5 - x) + Math.PI) / (2 * Math.PI) * RING_SECTORS));

    // The share of a dot's ring that the image shows (RING_SECTORS). Per sector, what the image lets through on the
    // band of the ring's width just inside the ring, over what the model does, is k: 1, or (1 − α)ⁿ with n layers
    // under the dot that the model lacks. The share is 1 + the mean of k·T modeled − T shown on the ring, over the
    // ring's own part there, k · T · a / (1 − α·m − a·m_ring) per unit of ring. The median over sectors, NaN with
    // too few unmasked. Without k, a real dot on richness's band, the band gone from the model, had 0.78 of its ring
    // at best, and two dots in one place 0.53. (Not in layers, as fillShown: a ring nearly opaque is many layers.)
    function ringShown(x, y) {
        const { radius: r, ring, alpha } = style;
        const ri = ring.inner * r;
        const ro = (ring.outer ?? 1) * r;
        const inside = Math.max(0, 2 * ri - ro);
        const T = model.transmittance;
        const sectors = Array.from({ length: RING_SECTORS }, () => ({ rim: 0, rimT: 0, rimW: 0, own: 0, inner: 0, innerT: 0, innerW: 0 }));
        for (let j = Math.max(0, Math.floor(y - r - 1)); j <= Math.min(height - 1, y + r + 1); j++) {
            for (let i = Math.max(0, Math.floor(x - r - 1)); i <= Math.min(width - 1, x + r + 1); i++) {
                const p = j * width + i;
                if (!weight[p])
                    continue;
                const m = pixelCoverage(x, y, r, i, j);
                if (!(m > 0))
                    continue;
                const within = pixelCoverage(x, y, ri, i, j);
                const mRing = (ro < r ? pixelCoverage(x, y, ro, i, j) : m) - within;
                const mInner = within - pixelCoverage(x, y, inside, i, j);
                const modeled = transmittanceOf(modelT(p));
                const s = sectors[sectorOf(x, y, i, j)];
                s.rim += mRing * imageT(p);
                s.rimT += mRing * modeled;
                s.rimW += mRing;
                s.own += mRing * T[p] * ring.alpha / (1 - alpha * m - ring.alpha * mRing);
                s.inner += mInner * imageT(p);
                s.innerT += mInner * modeled;
                s.innerW += mInner;
            }
        }
        const shown = sectors.filter(s => s.rimW >= RING_SECTOR_MIN_PIXELS && s.innerW >= RING_SECTOR_MIN_PIXELS && s.own > 0 && s.innerT > 0)
            .map(s => 1 + (s.inner / s.innerT * s.rimT - s.rim) / (s.inner / s.innerT * s.own)).sort((a, b) => a - b);
        return shown.length >= RING_MIN_SECTORS ? shown[Math.floor(shown.length / 2)] : NaN;
    }

    // The dots the image shows at a dot's place beyond what lies under them: per sector, 1 + the layers the model
    // lacks inside the dot's ring − those it lacks just outside its rim; the median over sectors, NaN with too few
    // unmasked. A dot on a band the model doesn't have reads 1 (the band is missing on both sides of its rim), a dot
    // put there to explain the band reads 0.
    function fillShown(x, y) {
        const { radius: r, ring, blur = 0 } = style;
        const ri = ring.inner * r;
        const from = r + FILL_OUTSIDE[0] + 2 * blur;
        const to = r + FILL_OUTSIDE[1] + 2 * blur;
        const sectors = Array.from({ length: RING_SECTORS }, () => ({ inner: 0, innerW: 0, outer: 0, outerW: 0 }));
        for (let j = Math.max(0, Math.floor(y - to - 1)); j <= Math.min(height - 1, y + to + 1); j++) {
            for (let i = Math.max(0, Math.floor(x - to - 1)); i <= Math.min(width - 1, x + to + 1); i++) {
                const p = j * width + i;
                if (!weight[p])
                    continue;
                const d = Math.hypot(i + 0.5 - x, j + 0.5 - y);
                const inner = d < ri - blur;
                if (!inner && !(d >= from && d < to))
                    continue;
                const lack = lacking(p);
                if (Number.isNaN(lack))
                    continue;
                const s = sectors[sectorOf(x, y, i, j)];
                if (inner) {
                    s.inner += lack;
                    s.innerW++;
                }
                else {
                    s.outer += lack;
                    s.outerW++;
                }
            }
        }
        const shown = sectors.filter(s => s.innerW >= RING_SECTOR_MIN_PIXELS && s.outerW >= RING_SECTOR_MIN_PIXELS)
            .map(s => 1 + s.inner / s.innerW - s.outer / s.outerW).sort((a, b) => a - b);
        return shown.length >= RING_MIN_SECTORS ? shown[Math.floor(shown.length / 2)] : NaN;
    }

    // What the removed dots explained lies under the dots left, in their color: the layers the model lacks, averaged
    // over UNDER_SMOOTH px either way and rounded (a band is wide and flat; a ring the model has a little off its
    // place is narrow, and averages out), are divided out of the fit's image, as an overlay is out of the image
    // itself (background.js). Else a dot on the band moves to cover more of it: on synthetic bands, dots up to 4 px
    // off, and 0.13 px with the band divided out. O(pixels).
    function divideUnder() {
        const q = 1 - style.alpha;
        const sum = new Float64Array((width + 1) * (height + 1));
        const known = new Float64Array((width + 1) * (height + 1));
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const p = y * width + x;
                const lack = weight[p] ? lacking(p) : NaN;
                const k = (y + 1) * (width + 1) + x + 1;
                sum[k] = (Number.isNaN(lack) ? 0 : Math.max(0, lack)) + sum[k - 1] + sum[k - width - 1] - sum[k - width - 2];
                known[k] = (Number.isNaN(lack) ? 0 : 1) + known[k - 1] + known[k - width - 1] - known[k - width - 2];
            }
        }
        const box = (I, x0, y0, x1, y1) => I[y1 * (width + 1) + x1] - I[y0 * (width + 1) + x1] - I[y1 * (width + 1) + x0] + I[y0 * (width + 1) + x0];
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const p = y * width + x;
                const rect = [Math.max(0, x - UNDER_SMOOTH), Math.max(0, y - UNDER_SMOOTH), Math.min(width, x + UNDER_SMOOTH + 1), Math.min(height, y + UNDER_SMOOTH + 1)];
                const under = weight[p] && box(known, ...rect) ? Math.round(box(sum, ...rect) / box(known, ...rect)) : 0;
                if (under) {
                    shownT[p] = Math.min(1, imageT(p) / q ** under);
                    imgT[p] = model.valueOf(shownT[p]);
                }
            }
        }
    }

    /**
     * Removes the dots of a translucent, outlined family whose rings the image doesn't show (RING_MIN_SHOWN); dots
     * placed by hand stay, and dots within MERGE_RADII × r of one whose ring shows. Where any went, so do the
     * dots left that show no more inside them than around them (FILL_MIN_SHOWN). Returns how many went. Nothing is
     * born afterwards: what such a dot explained (a band in the dots' color) is left to the residual.
     * O(rounds · dots · r²).
     */
    function ringless() {
        const { ring, radius, alpha, blur = 0, layered } = style;
        if (!ring || layered || !(alpha > 0 && alpha < 1) || ((ring.outer ?? 1) - ring.inner) * radius < RING_MIN_WIDTH_BLURS * blur)
            return 0;
        const gone = [];
        for (;;) {
            const shown = [...pos].filter(([id]) => !pinned.has(id)).map(([id, p]) => ({ id, s: ringShown(p.x, p.y) })).filter(q => !Number.isNaN(q.s));
            // (a dot almost at a dot whose ring shows may be a second one under that ring, a tie: it stays. bench2
            // stroked-dots: of three dots within 4 px, two of them 1 px apart, one read 0.18)
            const close = (a, b) => Math.hypot(pos.get(a.id).x - pos.get(b.id).x, pos.get(a.id).y - pos.get(b.id).y) <= MERGE_RADII * radius;
            const tied = q => shown.some(o => o !== q && o.s >= RING_MIN_SHOWN && close(o, q));
            const out = shown.filter(q => q.s < RING_MIN_SHOWN && !tied(q));
            if (!out.length)
                break;
            // Two of them almost in one place wait until the others have gone, whose rings, drawn across theirs, spoil
            // the reading (a tie on a synthetic band's line read 0.34 and 0.41 among them, 1.72 for the one left).
            // Then the lesser of the two goes, and the other is read again: they may have one real dot's ring between
            // them, a dot of the model on either side of its place.
            const partners = q => out.filter(o => o !== q && close(o, q));
            const alone = out.filter(q => !partners(q).length);
            const lesser = out.filter(q => partners(q).every(o => o.s > q.s || (o.s === q.s && o.id > q.id)));
            for (const q of alone.length ? alone : lesser) {
                gone.push(pos.get(q.id));
                remove(q.id);
            }
        }
        if (!gone.length)
            return 0;
        // What the removed dots explained is missing from the model now, under the dots left there too: a dot with
        // no more inside it than just outside its rim is that, not a dot. One at a time, the one with the least
        // ring first: the dots it lay on read no better than it until it has gone (a tie on a synthetic band with
        // such a dot under it: −0.05, −0.00 and −0.03, their rings 2.57, 2.52 and 0.12). Then the band is divided out
        // and the dots placed again (divideUnder); no ring is read again.
        for (;;) {
            let least = null;
            for (const [id, p] of pos) {
                if (pinned.has(id) || !(fillShown(p.x, p.y) < FILL_MIN_SHOWN))
                    continue;
                const ringed = ringShown(p.x, p.y);
                const s = Number.isNaN(ringed) ? -Infinity : ringed;
                if (!least || s < least.s)
                    least = { id, s };
            }
            if (!least)
                break;
            gone.push(pos.get(least.id));
            remove(least.id);
        }
        divideUnder();
        refineAll();
        return gone.length;
    }

    // robust residual sd over unmasked pixels the model covers (inside dots)
    function noiseSigma() {
        const res = [];
        const T = model.transmittance;
        for (let p = 0; p < n; p++) {
            if (weight[p] && T[p] < 0.999)
                res.push(Math.abs(imgT[p] - modelT(p)));
        }
        if (!res.length)
            return NaN;
        res.sort((a, b) => a - b);
        return 1.4826 * res[Math.floor(res.length / 2)];
    }

    /**
     * Per-dot uncertainty and flags: position standard errors from the loss curvature (σ / √H per axis), the
     * removal margin in units of λ, the visible fraction of the disc, and the model's overlap count at the center.
     * Sorted by x; ids[i] is the fit's id of dots[i].
     */
    function assess() {
        const sigma = noiseSigma();
        const q = 1 - style.alpha;
        const out = [];
        for (const id of [...pos.keys()]) {
            const p = pos.get(id);
            const rect = union(model.influenceRect(p.x - UNCERTAINTY_STEP, p.y - UNCERTAINTY_STEP), model.influenceRect(p.x + UNCERTAINTY_STEP, p.y + UNCERTAINTY_STEP));
            const L0 = loss(rect);
            const curv = [];
            const foot = union(model.footprint(p.x - UNCERTAINTY_STEP, p.y - UNCERTAINTY_STEP), model.footprint(p.x + UNCERTAINTY_STEP, p.y + UNCERTAINTY_STEP));
            for (const [dx, dy] of [[1, 0], [0, 1]]) {
                const snap = model.snapshot(foot);
                model.move(id, p.x + dx * UNCERTAINTY_STEP, p.y + dy * UNCERTAINTY_STEP);
                const Lp = loss(rect);
                model.move(id, p.x - dx * UNCERTAINTY_STEP, p.y - dy * UNCERTAINTY_STEP);
                const Lm = loss(rect);
                model.restore(snap);
                curv.push((Lp + Lm - 2 * L0) / UNCERTAINTY_STEP ** 2);
            }
            const visible = visibleFraction(p.x, p.y);
            const cp = Math.min(height - 1, Math.max(0, Math.floor(p.y))) * width + Math.min(width - 1, Math.max(0, Math.floor(p.x)));
            const T = model.transmittance[cp];
            const depth = q > 0 && T > 0 ? Math.log(T) / Math.log(q) : 1;
            const margin = removalGain(id) / lambda;
            const flags = [];
            if (margin < FLAG_MARGIN)
                flags.push('weak');
            if (visible < FLAG_VISIBLE)
                flags.push('hidden');
            if (depth > style.measuredLevels + 0.5)
                flags.push('deep');
            out.push({
                id,
                x: p.x, y: p.y,
                seX: curv[0] > 0 ? sigma / Math.sqrt(curv[0]) : Infinity,
                seY: curv[1] > 0 ? sigma / Math.sqrt(curv[1]) : Infinity,
                margin, visible, depth: Math.round(depth * 10) / 10, flags,
                ...(style.layered ? { z: model.zOf(id) } : {}),
            });
        }
        out.sort((a, b) => a.x - b.x || a.y - b.y);
        const ids = out.map(d => d.id);
        for (const d of out)
            delete d.id;
        return { dots: flagClose(out, style.radius), sigma, ids };
    }

    return {
        get style() {
            return style;
        },
        lambda, weight, imgT,
        add, remove, refineAll, refineDot, pin: id => pinned.add(id), tether: (id, reach) => tethers.set(id, { ...pos.get(id), reach }), births, splits, relocations, deaths, merges, mergeCoincident, fitFills, refitRadius, ringless, totalLoss, assess, bestZ,
        get birthFailures() {
            return birthFailures;
        },
        modelImage: () => renderDots(background, [...pos.values()], style),
        dots: () => [...pos.values()].map(p => ({ x: p.x, y: p.y })),
        ids: () => [...pos.keys()],
        position: id => pos.get(id),
        /** ids of dots within distance d of (x, y) */
        near,
        /** report the dots as they are to opts.onStep, as stage `kind` */
        step: kind => onStep?.({ kind, dots: [...pos].map(([id, p]) => ({ id, x: p.x, y: p.y })) }),
    };
}

/**
 * Run the whole fit.
 *
 * @param {FitInput} input  with D
 * @param {object} [opts]
 * @param {boolean} [opts.refitRadius]  default true
 * @param {{x: number, y: number}[]} [opts.initial]  start from these centers instead of the Hough candidates
 * @param {boolean} [opts.fewerDoubles]  a dot overlapping another of its family must explain more (DOUBLE_PRICE)
 * @param {function(FitStep): void} [opts.onStep]  every step, unthrottled: the candidates, each refinement sweep,
 *   each birth and the dots each round leaves (deaths and merges done); a fit run again larger (doubled dots) starts
 *   again with its own candidates
 * @param {function({stage: string, round: number, dots: {x: number, y: number}[], loss: number}): void} [onProgress]
 *   called as the fit goes, at most every PROGRESS_INTERVAL ms
 * @returns {FitResult}
 */
export function fitDots(input, opts = {}, onProgress = () => {}) {
    if (!(input.style.radius > 0))
        throw new Error('The dot radius is unknown: set it before fitting.');
    let res = fitOnce(input, opts, onProgress);
    // Opaque dots don't come in near-coincident pairs. When most do, the radius is too small: a disc can't cover a
    // dot, so the fit puts in two, and the radius refit settles small because the pairs already cover it
    // (beeswarm-boxplot's gray at 8.7 px: 474 dots, 352 in close pairs; at 9.2, 282 and none). Fit again larger.
    const doubled = r => r.pairs.close > DOUBLED_MAX_SHARE * r.pairs.dots;
    // Fit again, a little larger, from the Hough candidates at that radius and the dots the last fit found away from
    // them (withSeeds): from the candidates alone, it had to find again by births the dots their votes miss, those
    // mostly masked (beeswarm-boxplot's red: 60 of 388, by the box plot's lines)
    const larger = r => fitOnce({ ...input, seeds: r.dots.map(({ x, y }) => ({ x, y })), style: { ...input.style, radius: r.radius + DOUBLED_RADIUS_STEP } }, opts, onProgress);
    if (input.style.alpha >= 1 && !input.style.layered && (opts.refitRadius ?? true)) {
        let k = 0;
        for (; k < DOUBLED_MAX_BUMPS && doubled(res); k++) {
            const next = larger(res);
            next.log.unshift({ stage: 'doubled', radius: res.radius, close: res.pairs.close, dots: res.pairs.dots });
            next.ms += res.ms; // the time of the fits before it too
            res = next;
        }
        const objective = r => r.loss + r.lambda * r.dots.length;
        for (; k < DOUBLED_MAX_BUMPS && res.pairs.coincident >= COINCIDENT_MIN_PAIRS; k++) {
            const next = larger(res);
            next.ms += res.ms;
            if (objective(next) >= objective(res)) {
                res.ms = next.ms;
                break;
            }
            next.log.unshift({ stage: 'coincident', radius: res.radius, pairs: res.pairs.coincident, dots: res.pairs.dots });
            res = next;
        }
    }
    return res;
}

/**
 * The share of a disc's area that another of the same radius covers, their centers u radii apart.
 *
 * @param {number} u  distance over radius
 * @returns {number}  0–1
 */
export function discOverlap(u) {
    if (u >= 2)
        return 0;
    return (2 * Math.acos(u / 2) - (u / 2) * Math.sqrt(4 - u * u)) / Math.PI;
}

// pairs of dots closer than d (px), by a sweep in x: O(n log n) plus the pairs within d in x
function coincidentPairs(dots, d) {
    const xs = dots.map(p => [p.x, p.y]).sort((a, b) => a[0] - b[0]);
    let pairs = 0;
    for (let i = 0; i < xs.length; i++) {
        for (let j = i + 1; j < xs.length && xs[j][0] - xs[i][0] < d; j++) {
            if (Math.hypot(xs[j][0] - xs[i][0], xs[j][1] - xs[i][1]) < d)
                pairs++;
        }
    }
    return pairs;
}

// The first centers: Hough's, and the estimate's seeds (centers it found otherwise) not within HOUGH_NMS_RADII × r of
// one of them; the fit then keeps only those that pay for themselves
function withSeeds(centers, seeds, r) {
    if (!seeds?.length)
        return centers;
    const near = s => centers.some(c => Math.hypot(c.x - s.x, c.y - s.y) < HOUGH_NMS_RADII * r);
    return [...centers, ...seeds.filter(s => !near(s))];
}

// Whether two sets of dots are the same up to tol (px): as many, and each of b within tol of one of a. By a sweep in x:
// O(n log n) plus the pairs within tol in x.
function sameDots(a, b, tol) {
    if (a.length !== b.length)
        return false;
    const xs = a.map(p => [p.x, p.y]).sort((u, v) => u[0] - v[0]);
    for (const p of b) {
        let lo = 0;
        let hi = xs.length;
        while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (xs[mid][0] < p.x - tol)
                lo = mid + 1;
            else
                hi = mid;
        }
        let found = false;
        for (let i = lo; i < xs.length && xs[i][0] <= p.x + tol && !found; i++)
            found = Math.hypot(xs[i][0] - p.x, xs[i][1] - p.y) <= tol;
        if (!found)
            return false;
    }
    return true;
}

// fitDots without the radius check for doubled dots
function fitOnce(input, opts, onProgress) {
    const t0 = Date.now();
    const fit = createFit(input, opts);
    const { width, height } = input.image;
    const log = [];
    let lastReport = 0;
    const report = (stage, round, force = false) => {
        const now = Date.now();
        if (!force && now - lastReport < PROGRESS_INTERVAL)
            return;
        lastReport = now;
        onProgress({ stage, round, dots: fit.dots(), loss: fit.totalLoss() + fit.lambda * fit.ids().length });
    };
    const st = input.style;
    const ringOnly = st.alpha === 0 && st.ring;
    const initial = opts.initial ?? withSeeds(ringOnly ? ringCenters(input.D, fit.weight, width, height, st.radius, st.ring.inner, RING_MIN_ARC_FIRST)
        : houghCenters(input.D, fit.weight, width, height, st.radius), input.seeds, st.radius);
    for (const c of initial)
        fit.add(c.x, c.y);
    fit.step('candidates');
    log.push({ stage: 'candidates', dots: initial.length });
    report('candidates', 0, true);
    let tabu = [];
    let last = null; // the dots as the last round left them
    const splitTabu = []; // kept across rounds: a split that failed fails again unless the dot moves
    const relocateTabu = []; // the same for relocations
    let rounds = 0;
    for (let round = 1; round <= MAX_ROUNDS; round++) {
        rounds = round;
        const tr = Date.now();
        let sweeps = fit.refineAll();
        // outlined dots: each fill's own value, then the positions it frees
        if (st.layered && fit.fitFills())
            sweeps += fit.refineAll();
        const msRefine = Date.now() - tr;
        report('refine', round);
        // a site that failed may succeed once its neighbors have moved: forget failures each round
        tabu = [];
        const tb = Date.now();
        const born = fit.births(tabu);
        const split = fit.splits(splitTabu);
        const relocated = fit.relocations(relocateTabu);
        if (born || split || relocated)
            fit.refineAll();
        const msBirths = Date.now() - tb;
        report('births', round);
        const td = Date.now();
        const died = fit.deaths();
        const merged = fit.merges();
        fit.step('round');
        log.push({ stage: 'round', round, sweeps, born, split, relocated, failed: fit.birthFailures, died, merged, dots: fit.ids().length, msRefine, msBirths, msDeathsMerges: Date.now() - td });
        report('round', round, true);
        if (!born && !split && !relocated && !died && !merged)
            break;
        // A round can undo its own moves: a birth or a split the refinement then moves where deaths remove it, and
        // the next round makes it again (beeswarm-boxplot's red: a dot by a box's side born where 0.169 of it shows,
        // refined to 0.141, under MIN_VISIBLE_OPAQUE, removed, in every round to MAX_ROUNDS: half the family's time).
        // Each such round leaves the dots the last one did, so that ends the rounds.
        const now = fit.dots();
        if (last && sameDots(last, now, SAME_ROUND_RADII * fit.style.radius)) {
            log.push({ stage: 'repeated', round });
            break;
        }
        last = now;
    }
    if (opts.refitRadius ?? true) {
        const tr = Date.now();
        const r = fit.refitRadius();
        fit.refineAll();
        tabu = [];
        const born = fit.births(tabu);
        const died = fit.deaths();
        if (born || died)
            fit.refineAll();
        log.push({ stage: 'radius', radius: r, born, died, dots: fit.ids().length, ms: Date.now() - tr });
        report('radius', rounds, true);
    }
    // fitDots' radius checks read the pairs as the rounds left them: merged, a radius too small would hide its sign
    const left = fit.dots();
    const pairs = {
        dots: left.length,
        close: flagClose(left.map(d => ({ ...d, flags: [] })), fit.style.radius, MERGE_RADII).filter(d => d.flags.includes('close')).length,
        coincident: coincidentPairs(left, COINCIDENT_RADII * fit.style.radius),
    };
    if (st.alpha >= 1 && !st.layered) {
        const merged = fit.mergeCoincident();
        if (merged)
            fit.refineAll();
        log.push({ stage: 'coincident merges', merged, dots: fit.ids().length });
    }
    const ringless = fit.ringless();
    if (ringless)
        log.push({ stage: 'rings', removed: ringless, dots: fit.ids().length });
    const ta = Date.now();
    const { dots, sigma } = fit.assess();
    log.push({ stage: 'assess', ms: Date.now() - ta });
    return {
        dots, radius: fit.style.radius, sigma, lambda: fit.lambda,
        loss: fit.totalLoss(), rounds, log, ms: Date.now() - t0, pairs,
    };
}

/**
 * Set or clear each dot's 'close' flag: another dot of the same family within FLAG_CLOSE_RADII · r. O(n log n) and
 * in place.
 *
 * @param {{x: number, y: number, flags: string[]}[]} dots  one family's, px
 * @param {number} radius  px
 * @param {number} [radii]  the distance, × r, for counting pairs at another (the fit's doubled radius)
 * @returns {{x: number, y: number, flags: string[]}[]}  the same array
 */
export function flagClose(dots, radius, radii = FLAG_CLOSE_RADII) {
    const close = radii * radius;
    const order = dots.map((_, i) => i).sort((a, b) => dots[a].x - dots[b].x);
    const near = new Set();
    // in x order, a dot's close neighbors follow it within `close` in x
    for (let a = 0; a < order.length; a++) {
        const p = dots[order[a]];
        for (let b = a + 1; b < order.length && dots[order[b]].x - p.x < close; b++) {
            const q = dots[order[b]];
            if (Math.hypot(q.x - p.x, q.y - p.y) < close) {
                near.add(order[a]);
                near.add(order[b]);
            }
        }
    }
    dots.forEach((d, i) => {
        d.flags = d.flags.filter(f => f !== 'close');
        if (near.has(i))
            d.flags.push('close');
    });
    return dots;
}

/**
 * Re-refine the dots near (x, y) after a manual edit, leaving the rest where they are, and assess them all.
 * The dot set itself is kept as given: no births or deaths, since the user just decided what is there.
 *
 * Outlined dots keep their drawing order (z); one marked `added` is placed where in its neighbors' order it fits
 * best (bestZ), after the others are in. Dots marked `pinned` (placed or moved by hand) stay where they are: the
 * user's placement overrides the fit's. An `added` dot settles within `reach` of where it was put: the app gives
 * the pointer's precision there, a few screen pixels, which zoomed in is a fraction of an image pixel, so that a
 * dot placed with care isn't carried off to a better fit elsewhere.
 *
 * @param {FitInput} input
 * @param {{x: number, y: number, z?: number, added?: boolean, pinned?: boolean}[]} dots  px
 * @param {number} x  px, the edit
 * @param {number} y  px
 * @param {number} [reach]  px, how far an added dot may settle from where it was put (default: any distance)
 * @returns {{dots: FittedDot[], sigma: number, lambda: number, from: number[]}}  dots sorted by x; from[i]: the index
 *   in `dots` of dots[i]
 */
export function refitNear(input, dots, x, y, reach = Infinity) {
    const fit = createFit(input);
    const idOf = new Array(dots.length);
    dots.forEach((d, i) => {
        if (!d.added)
            idOf[i] = fit.add(d.x, d.y, d.z);
    });
    dots.forEach((d, i) => {
        if (d.added)
            idOf[i] = fit.add(d.x, d.y, input.style.layered ? fit.bestZ(d.x, d.y) : undefined);
    });
    dots.forEach((d, i) => {
        if (d.pinned)
            fit.pin(idOf[i]);
    });
    dots.forEach((d, i) => {
        if (d.added && reach < Infinity)
            fit.tether(idOf[i], reach);
    });
    fit.refineAll(fit.near(x, y, NEIGHBOR_RADII * input.style.radius));
    const { dots: assessed, sigma, ids } = fit.assess();
    const indexOf = new Map(idOf.map((id, i) => [id, i]));
    return { dots: assessed, sigma, lambda: fit.lambda, from: ids.map(id => indexOf.get(id)) };
}
