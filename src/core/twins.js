// Outlined twins of a plain opaque family: some of its dots drawn again in its fill color with a thick dark outline
// (R's boxplot over a beeswarm: the outliers are pch 21 circles, black rings stroked on the dots' own edge, the fill
// left about half the radius). Read as plain dots, the ring is other ink and the mask's margin around it leaves a
// few pixels of fill, too little to place a dot (beeswarm-boxplot: 21 of its 43 misses). They are a family of their
// own, fitted by their rings in drawing order as outlined dots are (outline.js), with the plain family's fit kept
// off them.
//
// The ring image for the fill and a black outline (opaque.js familyRings) also reads other black marks beside the
// fill as ring: whisker dashes and crosses over a lane of plain dots stand in for rings where the openings, which
// take out longer lines, leave them (beeswarm-boxplot's grays: 12 phantom dots). So the twins are first found in
// the image: fills small for the family's radius whose circle at that radius is dark nearly all the way around (on
// beeswarm-boxplot every outlier 1.00 of it, and every other center 0.53 or less), and the ring image is read only
// near them.

import { familyRings } from './opaque.js';
import { outlinesInP } from './outline.js';
import { colorMask } from './image.js';
import { components8 } from './layers.js';
import { CLUSTER_TOL } from './scan.js';

const OUTLINE = [0, 0, 0]; // the twins' outline color: black, as R and most plotting systems draw them
// A twin's fill shows to at most TWIN_MAX_FILL × the plain radius: past it, the plain family's fit sees enough of
// the fill to find the dot itself (bench-d3 swarm-box-oscc's outliers, rings 2 px wide on r 6.3: 0.72–0.73), and
// does. Below it, measured as here (the fill's radius from its area): beeswarm-boxplot 0.49–0.52 (red) and 0.45–0.62
// (gray), swarm-box-ringed 0.51–0.53, swarm-box-dashed 0.58–0.60. Midway. At least TWIN_MIN_FILL: a ring with no fill
// is a hollow one (outline.js findHollowRings)
const TWIN_MAX_FILL = 0.67; // × the plain family's radius
const TWIN_MIN_FILL = 0.2; // × the plain family's radius
const TWIN_SAMPLES = 64; // points on the circle at the plain radius
const TWIN_MIN_INK = 0.75; // share of them dark
// dark: nearer the outline than this share of the fill's distance from it (beeswarm-boxplot: ring cores 38–44
// units from black, the red fill 245 from it)
const DARK_SHARE = 0.5;
// (one, with a sibling twin's ring: a box plot often has a single outlier in a lane)
const TWIN_MIN_DOTS = 2;
// the ring image is read within this × the plain radius of a twin's center: a ring stroked on the dot's edge
// reaches r plus half its width, which is less than r
const TWIN_REACH = 2; // × the plain family's radius
// isolated rings for the ring's style: the candidates already passed the test above, so two suffice
// (beeswarm-boxplot's gray outliers: two of three are apart). With fewer, a sibling twin's style, when the plain
// families' radii agree: a plot draws its outliers alike (bench-d3 swarm-box-ringed's grays: two of three touch)
const TWIN_MIN_RINGS = 2;

/**
 * The outlined twins of one plain opaque family, or null when it has none: their centers, fill color, and the ring
 * reading (outline.js outlinesInP) of their ring image, which is read only within TWIN_REACH × radius of the centers.
 *
 * Complexity: O(pixels) for the fill's components, then familyRings and outlinesInP (O(pixels · openings)) only when
 * TWIN_MIN_DOTS centers pass.
 *
 * @param {import('./image.js').RgbaImage} image
 * @param {number[]} fill  0–255, the plain family's color
 * @param {number} radius  px, the plain family's
 * @param {number[][]} backgrounds  0–255, the page's first
 * @param {number[][]} others  0–255, the other families' fill colors
 * @param {object} [opts]
 * @param {function({x: number, y: number}): boolean} [opts.inside]  the centers that count: those inside the plot
 * @param {{radius: number, inner: number, blur: number, alpha: number}} [opts.ring]  a sibling twin's ring style, for
 *   twins too few apart to measure their own (outline.js outlinesInP); then one twin is enough
 * @returns {{centers: {x: number, y: number, fill: number}[], color: number[], outline: number[], P: Float32Array,
 *            reading: import('./outline.js').RingReading}|null}  centers: px, with the fill's radius (px); color: the
 *   fills' median, 0–255; P: the ring image (0 where unread); reading: its rings (D, under, ring style)
 */
export function outlinedTwins(image, fill, radius, backgrounds, others, opts = {}) {
    const centers = twinCenters(image, fill, radius, opts.inside);
    if (centers.length < (opts.ring ? 1 : TWIN_MIN_DOTS))
        return null;
    const { width, height } = image;
    const { P, unknown } = familyRings(image, fill, OUTLINE, backgrounds, others, { darker: true, reach: radius });
    const reach = TWIN_REACH * radius;
    const near = new Uint8Array(width * height);
    for (const c of centers) {
        for (let y = Math.max(0, Math.floor(c.y - reach)); y < Math.min(height, Math.ceil(c.y + reach)); y++) {
            for (let x = Math.max(0, Math.floor(c.x - reach)); x < Math.min(width, Math.ceil(c.x + reach)); x++) {
                if (Math.hypot(x + 0.5 - c.x, y + 0.5 - c.y) <= reach)
                    near[y * width + x] = 1;
            }
        }
    }
    for (let p = 0; p < near.length; p++) {
        if (!near[p]) {
            P[p] = 0;
            unknown[p] = 1;
        }
    }
    const reading = outlinesInP(P, width, height, unknown, { wide: true, minRings: TWIN_MIN_RINGS, ring: opts.ring });
    if (!reading)
        return null;
    return { centers: centers.map(({ x, y, fill: f }) => ({ x, y, fill: f })), color: fillColor(image, centers), outline: OUTLINE, P, reading };
}

// Fill components small for the radius whose circle at the radius is dark nearly all the way around: their
// centroids, with the fill's radius (from its area) and its pixels
function twinCenters(image, fill, radius, inside) {
    const { width, height, data } = image;
    const own = colorMask(image, fill, CLUSTER_TOL);
    const darkTol = DARK_SHARE * Math.hypot(fill[0] - OUTLINE[0], fill[1] - OUTLINE[1], fill[2] - OUTLINE[2]);
    const dark = (x, y) => {
        const xi = Math.floor(x);
        const yi = Math.floor(y);
        if (xi < 0 || yi < 0 || xi >= width || yi >= height)
            return false;
        const q = 4 * (yi * width + xi);
        return Math.hypot(data[q] - OUTLINE[0], data[q + 1] - OUTLINE[1], data[q + 2] - OUTLINE[2]) < darkTol;
    };
    const out = [];
    for (const comp of components8(own, width, height)) {
        const f = Math.sqrt(comp.pixels.length / Math.PI);
        if (f < TWIN_MIN_FILL * radius || f > TWIN_MAX_FILL * radius)
            continue;
        let sx = 0;
        let sy = 0;
        for (const p of comp.pixels) {
            sx += p % width + 0.5;
            sy += Math.floor(p / width) + 0.5;
        }
        const c = { x: sx / comp.pixels.length, y: sy / comp.pixels.length };
        if (inside && !inside(c))
            continue;
        let ink = 0;
        for (let k = 0; k < TWIN_SAMPLES; k++) {
            const a = 2 * Math.PI * k / TWIN_SAMPLES;
            if (dark(c.x + radius * Math.cos(a), c.y + radius * Math.sin(a)))
                ink++;
        }
        if (ink >= TWIN_MIN_INK * TWIN_SAMPLES)
            out.push({ ...c, fill: f, pixels: comp.pixels });
    }
    return out;
}

// the per-channel median of the twins' fill pixels, 0–255
function fillColor(image, centers) {
    const { data } = image;
    return [0, 1, 2].map(ch => {
        const v = centers.flatMap(c => c.pixels.map(p => data[4 * p + ch])).sort((a, b) => a - b);
        return v[Math.floor(v.length / 2)];
    });
}
