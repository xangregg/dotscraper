// Two families of one hue: translucent dots in two shades of a color line, at one opacity (bread1: ggplot2's grey15
// and black dots, both at α 0.6, on a gray panel). The second shade's dots lie on the first's color line, so the
// scan reads them as the first family's, at a count that isn't whole (a black dot over the panel, 92, is 1.52 grey15
// dots), and the fit doubles them; nor can the families be separated pixel by pixel (unmix.js), since their colors
// lie on one line. Here the second shade is found by its whole dots, and each patch of dot ink is given to the shade
// whose whole counts it shows: the other family's fit masks it.

import { colorDistance } from './image.js';
import { findLevels, countImage, FIT_C_TOL } from './levels.js';
import { isolatedDots, edgeBlur } from './shape.js';
import { buildMask, components8, squareFilter } from './layers.js';
import { unmixEstimates } from './unmix.js';
import { median } from './stats.js';

/** @typedef {import('./style.js').Estimate} Estimate */

const LEVEL_TOL = 6; // 0–255 units (RGB distance): a peak this near one of the family's levels is that level
// bread1's black dots: one stands alone, another touches two grey15 ones, and their level holds 1.8 dots' area
const MIN_DOTS = 1; // whole dots of the shade standing alone …
const MIN_LEVEL_AREA = 1.5; // … and its first level's flat pixels, × a dot's area (π r²)
const RADIUS_TOL = 0.1; // × the family's radius: the shade's dots are drawn at the family's size
const OVER_TOL = 4; // 0–255 units: a peak this near where the shade and the family overlap shows it
const VOTE_TOL = 6; // 0–255 units (RGB distance) from a whole count of a family over the pixel's background
const VOTE_LEVELS = 3; // whole counts that vote
const MIN_VOTES = 0.2; // × a dot's area (π r²): the shade's votes to take a patch of ink (a dot crossed by a line 5 px
                       // wide shows 0.27 of it flat) …
const VOTE_RATIO = 2; // … and this many times the family's
// A thin mark's pixels inside a dot belong to the dot's patch: the family's count opened by a square of half-side
// OPEN_RADII × r (layers.js linesThroughDots) is half a dot or more there, and nothing along the mark between dots
const OPEN_RADII = 0.4;

// the colors of n = 0 … K dots of color c at opacity α over B, as levels.js levelTable gives them
function shadeTable(B, c, alpha, K) {
    return Array.from({ length: K + 1 }, (_, n) => B.map((v, ch) => c[ch] + (v - c[ch]) * (1 - alpha) ** n));
}

/**
 * A second shade on a translucent family's color line: a flat color along the line that is none of the family's
 * levels, read as one dot of another color at the family's α, c₂ = B + (L − B) / α, when c₂ lies in the RGB cube, at
 * least MIN_DOTS whole dots of it stand alone at the family's radius, its level covers MIN_LEVEL_AREA dots, and
 * the image shows where it overlaps the family (one over a level of the other, either way, or two of it). Bread1's
 * marks and text in other grays, on the same line, are squares and glyphs, no dots. O(pixels · peaks).
 *
 * @param {import('./scan.js').Scan} scan  of the image as analyzed
 * @param {Estimate} est  a translucent family with a radius
 * @returns {{color: number[], level: object, D: Float32Array, isolated: object[], table: number[][]}|null}  c₂ (0–255),
 *   its first level (levels.js Level), its count image on the scan's image, its whole dots and its level table
 */
export function findShade(scan, est) {
    const { image, flat, tol } = scan;
    const { width, height } = image;
    const { line } = est.familyMeasure;
    const { alpha, radius, levels, measuredLevels } = est.style;
    const B = line.B;
    const proj = est.familyMeasure.proj;
    const found = findLevels({ image, flat, tol }, proj);
    const peaks = [...found.levels, ...found.beyond].map(L => L.color);
    const own = levels.slice(1, measuredLevels + 1);
    let best = null;
    for (const L of [...found.levels, ...found.beyond]) {
        if (own.some(c => colorDistance(c, L.color) <= LEVEL_TOL) || L.count < MIN_LEVEL_AREA * Math.PI * radius ** 2)
            continue;
        const raw = B.map((v, ch) => v + (L.color[ch] - v) / alpha);
        if (raw.some(v => v < -FIT_C_TOL || v > 255 + FIT_C_TOL))
            continue;
        const c2 = raw.map(v => Math.min(255, Math.max(0, v)));
        const over = [
            ...own.map(c => c2.map((v, ch) => v + (c[ch] - v) * (1 - alpha))),
            ...own.slice(0, 1).map(c => est.style.color.map((v, ch) => v + (L.color[ch] - v) * (1 - alpha))),
            c2.map((v, ch) => v + (L.color[ch] - v) * (1 - alpha)),
        ];
        if (!over.some(o => peaks.some(c => colorDistance(c, o) <= OVER_TOL)))
            continue;
        const table = shadeTable(B, c2, alpha, levels.length - 1);
        const D = countImage(proj, line, table, tol);
        const isolated = isolatedDots(D, width, height, tol).filter(d => !d.ringed && Math.abs(d.r - radius) <= RADIUS_TOL * radius);
        if (isolated.length >= MIN_DOTS && (!best || isolated.length > best.isolated.length))
            best = { color: c2, level: L, D, isolated, table };
    }
    return best;
}

// The colors of 1 … VOTE_LEVELS dots of a family over each background (0: the page, its measured levels there; k:
// layers' region k − 1, by the model)
function wholeColors(style, layers, K) {
    const page = style.levels.slice(1, K + 1);
    const regions = (layers?.regions ?? []).map(r => shadeTable(r.color, style.color, style.alpha, K).slice(1));
    return [page, ...regions];
}

/**
 * Each patch of dot ink given to the family or to its shade: its 8-connected pixels where either reads half a dot
 * or more, off the family's thin marks (a line through several dots would join them) but for their pixels inside a
 * dot (else a mark across a dot cuts it in pieces, each voting alone: bread1's black dots across the box outlines),
 * vote by the flat pixels within VOTE_TOL of a whole count of one family over the pixel's background and of no whole
 * count of the other. The shade takes a patch with MIN_VOTES of a dot's area and VOTE_RATIO times the family's votes; the family keeps the rest.
 * By RGB distance, not by count: over bread1's blue box a black dot (28, 54, 69) is 1.0 black dot and 1.98 grey15
 * ones, both whole within 0.02, but 18 units from two grey15 dots there. A patch holding dots of both shades goes
 * whole to one (bread1 has none). O(pixels · VOTE_LEVELS).
 *
 * @param {import('./image.js').RgbaImage} image  the image as analyzed
 * @param {Uint8Array} flat
 * @param {Estimate} fam
 * @param {Estimate} shade
 * @param {Uint8Array} thin  the family's thin marks (layers.js buildMask)
 * @param {{regions: {color: number[], mode: string}[], label: Uint8Array}|null} layers  background.js
 * @returns {Uint8Array}  per pixel: 0 no patch, 1 the family's, 2 the shade's
 */
export function shadeOwners(image, flat, fam, shade, thin, layers) {
    const { width, height, data } = image;
    const n = width * height;
    const colors = [wholeColors(fam.style, layers, VOTE_LEVELS), wholeColors(shade.style, layers, VOTE_LEVELS)];
    const under = r => (r >= 0 && layers.regions[r].mode === 'under' ? r + 1 : 0);
    const whole = (p, k) => {
        const bg = layers?.label ? under(layers.label[p] - 1) : 0;
        const v = [data[4 * p], data[4 * p + 1], data[4 * p + 2]];
        return colors[k][bg].some(c => colorDistance(c, v) <= VOTE_TOL);
    };
    const k = Math.max(1, Math.round(OPEN_RADII * fam.style.radius));
    const base = squareFilter(squareFilter(fam.D, width, height, k, false), width, height, k, true);
    const ink = new Uint8Array(n);
    for (let p = 0; p < n; p++)
        ink[p] = (fam.D[p] >= 0.5 || shade.D[p] >= 0.5) && (!thin[p] || base[p] >= 0.5) ? 1 : 0;
    const owner = new Uint8Array(n);
    const area = Math.PI * shade.style.radius ** 2;
    for (const comp of components8(ink, width, height)) {
        const votes = [0, 0];
        for (const p of comp.pixels) {
            if (!flat[p])
                continue;
            const f = whole(p, 0);
            const s = whole(p, 1);
            if (f !== s)
                votes[f ? 0 : 1]++;
        }
        const which = votes[1] >= MIN_VOTES * area && votes[1] >= VOTE_RATIO * votes[0] ? 2 : 1;
        for (const p of comp.pixels)
            owner[p] = which;
    }
    return owner;
}

/**
 * The estimates with a second shade after each translucent family that has one (findShade): its estimate, read
 * against the regions under the dots as the family's is (unmix.js), with the family's α and its own whole dots'
 * radius and blur; and on both, `ceded` (the pixels of the other's patches, shadeOwners), and on the shade,
 * `sharedThin`, the family's thin marks, which read as less than SOLID_COUNT of the darker shade (bread1's box
 * outlines, 72: 2 grey15 dots, 1.3 black ones) but are lines all the same (layers.js buildMask masks both).
 *
 * @param {import('./image.js').RgbaImage} work  the image as analyzed
 * @param {import('./scan.js').Scan} scan  its scan
 * @param {Estimate[]} estimates
 * @param {object|null} layers  background.js backgroundRegions'
 * @returns {Estimate[]}
 */
export function withShades(work, scan, estimates, layers) {
    const out = [];
    for (const est of estimates) {
        out.push(est);
        const fm = est.familyMeasure;
        if (fm?.kind !== 'translucent' || !est.style?.radius || est.style.alpha >= 1 || est.style.ring || !fm.proj)
            continue;
        const found = findShade(scan, est);
        if (!found)
            continue;
        const { alpha } = est.style;
        const edge = edgeBlur(found.D, work.width, found.isolated);
        const rgb = c => c.map(Math.round).join(', ');
        const style = {
            ...est.style, color: found.color, levels: found.table, measuredLevels: 1, inferredLevels: [],
            radius: median(found.isolated.map(d => d.r)), blur: Math.sqrt(Math.max(0, edge.sigma ** 2 - 1 / 12)),
        };
        const familyMeasure = {
            ...fm, seed: found.level.color, levels: [found.level], beyond: [],
            fit: { ...fm.fit, c: found.color }, pixels: found.level.count,
        };
        const note = `A second shade on the color line of the family of ${rgb(est.style.color)}: dots of ${rgb(found.color)}, at its opacity (${Math.round(100 * alpha)}%, taken from it), their one level seen (${rgb(found.level.color)}), the radius from ${found.isolated.length === 1 ? 'the one whole dot' : `${found.isolated.length} whole dots`} standing alone. Each patch of dot ink is this family's or that one's, by the whole counts it shows, and the other's fit masks it.`;
        const shadeEst = { ...est, familyMeasure, style, D: found.D, isolated: found.isolated, edge, notes: [note] };
        // read against the regions under the dots, and apart from other hues, as the family was
        const others = estimates.filter(e => e !== est);
        const shade = unmixEstimates(work, [shadeEst, ...others], scan.tol, layers)[0];
        const thin = buildMask(est.image, est).thin;
        const owner = shadeOwners(work, scan.flat, est, shade, thin, layers);
        const mine = k => owner.map(o => (o === k ? 1 : 0));
        out[out.length - 1] = { ...est, ceded: mine(2), notes: [...est.notes, `The dots of a second shade on its color line, ${rgb(found.color)}, are a family of their own; this family's fit masks them.`] };
        out.push({ ...shade, ceded: mine(1), sharedThin: thin });
    }
    return out;
}
