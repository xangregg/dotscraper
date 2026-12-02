// From an image to its dots. The app takes the steps one at a time, with the user's changes between them: the scan
// in a worker (scanFamilies), each family's mask on the page (excludedBoxes, familyClips, maskOptions), the fit in
// another worker (fitInput), and the dots' fill colors after it (dotFills). The bench and the tests take them all
// at once (extractAll). Both take them from here, so that the bench measures what the app does.

import { estimateFamilies } from './families.js';
import { backgroundColor } from './scan.js';
import { colorDistance } from './image.js';
import { restoreChroma, jpegNoise } from './jpeg.js';
import { detectAxes, plotBounds, clipEdges, backgroundColors } from './axes.js';
import { annotationBoxes } from './annotations.js';
import { buildMask, plotClips } from './layers.js';
import { fitDots } from './fit.js';
import { dotFamilies } from './outline.js';
import { paletteColors, paletteFamilies } from './colormap.js';
import { pageStroke } from './stroke.js';

/** @typedef {import('./image.js').RgbaImage} RgbaImage */
/** @typedef {import('./style.js').Estimate} Estimate */
/** @typedef {import('./axes.js').Axes} Axes */
/** @typedef {import('./axes.js').ClipEdge} ClipEdge */

// A family has ink inside the plot. One with next to none there is the axes' own ink: on ggplot2's gray theme at 300
// dpi the tick labels' gray and the tick marks', darker, are the two levels of a translucent "family" beside the
// dots', with no whole dot and so no radius, which stood in the app's list and stopped extractAll. Its ink is all
// beyond the axes.
const PLOT_MIN_INK = 0.01; // share of the family's ink that lies within the plot's bounds
// … its ink being the pixels its count image gives half a dot or more: the same image gave 0.1 or less to 8,000
// pixels of the gridlines' rims inside the plot, grays between the panel's and the page's
const INK_MIN_COUNT = 0.5;
const INK_MIN_DISTANCE = 30; // 0–255 units (RGB distance) from the page: ink, for inkExplained
const EXPLAINED_MARGIN = 0.02; // of the ink: how much more the image as decoded must explain to be kept unrestored
// α at most this for level 2 to show the overlaps (layered): a step of 1 − α of level 1's offset from the page past it
const LAYERED_MAX_ALPHA = 0.7; // (fibers-distance 0.50; read from noise and shading, 0.81–0.97)

// families with a radius: what can be fitted
function fittable(prepared) {
    return prepared.estimates.filter(e => e.style?.radius).length;
}

// Families read as translucent with their level 2 seen (flat pixels at it, not inferred) a clear step past level 1:
// overlaps that show as one more dot. Of two scans with as many fittable families, the one with more of them reads
// the overlaps that the other can't (fibers-distance: dots at α 0.5 with JPEG noise, no flat pixels at either level
// with exact colors, so one opaque family; noisy, level 2 at 6 flat pixels, the coincident pairs counted). A level 2
// inferred is no evidence: fanc2's opaque dots draw every overlap one flat black, which the noisy scan reads as level
// 3 of a family at α 0.72 with no pixel at level 2 (58 dots for 52, against 50 as opaque). Nor is a small step: the
// noisy scan read opaque families at α 0.81–0.97 from shading and noise (crimson's black text, 34 and 27, 524 dots
// for 180; tsne's gray, cattle's, reading's two fills), where level 2 lies within 0.2 of level 1's offset of it.
function layered(prepared) {
    return prepared.estimates.filter(e => e.style?.radius && e.familyMeasure?.kind === 'translucent' && e.style.alpha <= LAYERED_MAX_ALPHA
        && e.familyMeasure.levels.length >= 2 && !e.familyMeasure.levels[1].inferred).length;
}

// The share of the image's ink (pixels farther than INK_MIN_DISTANCE from the page) that the fittable families' dots
// hold (their D at INK_MIN_COUNT or more), 0–1: of two readings with as many families, the one that explains more of
// the image. O(pixels · families).
function inkExplained(prepared) {
    const { width, height, data } = prepared.image;
    const B = backgroundColor(prepared.image).color;
    const fits = prepared.estimates.filter(e => e.style?.radius && e.D);
    let ink = 0;
    let held = 0;
    for (let p = 0; p < width * height; p++) {
        if (colorDistance([data[4 * p], data[4 * p + 1], data[4 * p + 2]], B) < INK_MIN_DISTANCE)
            continue;
        ink++;
        if (fits.some(e => e.D[p] >= INK_MIN_COUNT))
            held++;
    }
    return ink ? held / ink : 0;
}

// The scan's result without the families that have no ink inside the plot (PLOT_MIN_INK). As it is when the axes
// bound nothing, or when no family would be left: then the axes are in doubt, not the families.
function insidePlot(prepared, bounds) {
    if (!bounds)
        return prepared;
    const { left, right, top, bottom } = bounds;
    const kept = prepared.estimates.filter(e => {
        if (!e.D)
            return true;
        const { width } = e.image;
        let ink = 0;
        let inside = 0;
        for (let p = 0; p < e.D.length; p++) {
            if (!(e.D[p] >= INK_MIN_COUNT))
                continue;
            ink++;
            const x = p % width + 0.5;
            const y = Math.floor(p / width) + 0.5;
            if ((left === null || x > left) && (right === null || x < right) && (top === null || y > top) && (bottom === null || y < bottom))
                inside++;
        }
        return inside >= PLOT_MIN_INK * ink;
    });
    return kept.length ? { ...prepared, estimates: kept } : prepared;
}

/**
 * The scan for an image's dot families (families.js estimateFamilies), with the choice of color matching.
 *
 * A PNG made from a JPEG (a screenshot of a web figure) fails the exact-color tests. With `tryNoisy`, which the
 * caller sets for an image that has JPEG noise (jpeg.js jpegNoise) and isn't a JPEG file, the image is scanned again
 * with noisy color matching, and that scan wins when it finds more families with a radius (all of them, when none
 * shows with exact colors), or as many with more of them translucent with their level 2 seen (layered). Not whenever the noise shows: restoring chroma cost pathogen precision (0.972 → 0.637),
 * which worked as it was. A family counts once it has a radius: without one it can't be fitted (step1: the blue dots,
 * radius unknown with exact colors, 5.4 px with noisy matching).
 *
 * When the noisy scan with the chroma restored wins, it is made again on the image as decoded, which is kept instead
 * when it finds as many families whose dots hold more of the ink (inkExplained, by EXPLAINED_MARGIN). A JPEG file's color is stored at half
 * resolution and bleeds across edges, but a PNG with JPEG noise may not have that, and where three colors meet the
 * restoration moves clean colors off their families' lines: step1's blue dots under its bands, (112, 161, 225) as
 * decoded and exactly what the band predicts, went to (126, 157, 208) and were masked, near its dark curve, dashed
 * line and red rings (as decoded, its two families hold 0.257 of the ink against 0.194; R 0.743 → 0.886). On the
 * bench's other noisy PNGs that switch (tegner, reward, kite1, beeswarm-boxplot, gc, healer, culicine) the image as
 * decoded shows no family with a radius, and they are restored as before. Only then, not against exact colors: as
 * decoded, expression's page read as two near-white families, one given its dots' radius, so it "found" two families
 * where exact colors found one (and its red dots, at 5.5 px, then failed for the one with no radius).
 *
 * With the plot's `bounds`, a family whose ink lies beyond them is left out (insidePlot).
 *
 * @param {RgbaImage} source  the image as decoded
 * @param {object} [opts]
 * @param {boolean} [opts.jpeg]  noisy color matching from the start (a JPEG file, or the user's choice)
 * @param {boolean} [opts.tryNoisy]
 * @param {{left: number|null, right: number|null, top: number|null, bottom: number|null}} [opts.bounds]  px, the
 *   plot's sides that the axes show (axes.js plotBounds)
 * @param {(label: string, fraction: number) => void} [opts.onProgress]  what is being done and the share of the
 *   whole done (0–1)
 * @returns {{work: RgbaImage, prepared: {image: RgbaImage, layers: object|null, estimates: Estimate[]},
 *            switched: boolean, restored: boolean, exact?: number, found?: number, explained?: number[]}}
 *   work: the image as analyzed (the source, or its chroma restored); prepared: estimateFamilies' result on it;
 *   switched: the noisy scan won, with `found` fittable families against `exact`; restored: work is the chroma
 *   restored; explained: inkExplained of the noisy scan restored and as decoded (0–1)
 */
export function scanFamilies(source, opts = {}) {
    const { jpeg = false, tryNoisy = false } = opts;
    const report = opts.onProgress ?? (() => {});
    // the noisy passes take about as long as the first (beeswarm-boxplot: 19 s and 33 s), so each gets a third of the
    // bar (the third is made only when the second wins)
    const share = tryNoisy ? 1 / 3 : 1;
    const work = jpeg ? restoreChroma(source) : source;
    const first = scanPass(work, 'first', { jpeg, bounds: opts.bounds, onProgress: (label, f) => report(label, share * f) });
    if (!tryNoisy)
        return { work, prepared: first, switched: false, restored: jpeg };
    const pass = (image, which, k) => scanPass(image, which, { bounds: opts.bounds, onProgress: (label, f) => report(label, share * (k + f)) });
    const restored = restoreChroma(source);
    const noisy = pass(restored, 'noisy', 1);
    let choice = scanChoice(first, noisy);
    let plain = null;
    if (choice) {
        report('Trying noisy color matching: done', 1);
    }
    else {
        plain = pass(source, 'plain', 2);
        choice = scanChoice(first, noisy, plain);
    }
    const { pass: which, ...outcome } = choice;
    const images = { first: work, noisy: restored, plain: source };
    return { work: images[which], prepared: { first, noisy, plain }[which], ...outcome };
}

/**
 * One pass of the scan (scanFamilies): 'first' with the color matching asked for, 'noisy' (noisy matching on the
 * image with its chroma restored) or 'plain' (noisy matching on the image as decoded). The app runs the passes of
 * an image at once, each in a worker of its own, and scanChoice picks among them as scanFamilies does.
 *
 * @param {RgbaImage} image  the image the pass reads: for 'noisy', the chroma restored (jpeg.js restoreChroma)
 * @param {'first'|'noisy'|'plain'} which
 * @param {object} [opts]
 * @param {boolean} [opts.jpeg]  for 'first': noisy color matching (the others always match noisily)
 * @param {{left: number|null, right: number|null, top: number|null, bottom: number|null}} [opts.bounds]  px
 * @param {(label: string, fraction: number) => void} [opts.onProgress]  the pass's own share done (0–1); the noisy
 *   passes' labels begin "Trying noisy color matching: "
 * @returns {{image: RgbaImage, layers: object|null, estimates: Estimate[]}}  estimateFamilies' result, without the
 *   families beyond the plot (insidePlot)
 */
export function scanPass(image, which, opts = {}) {
    const report = opts.onProgress ?? (() => {});
    const jpeg = which === 'first' ? !!opts.jpeg : true;
    const onProgress = which === 'first' ? report
        : (label, f) => report(`Trying noisy color matching: ${label.charAt(0).toLowerCase()}${label.slice(1)}`, f);
    return insidePlot(estimateFamilies(image, { jpeg, bounds: opts.bounds, onProgress }), opts.bounds);
}

/**
 * Which pass of the scan stands, from those made so far (scanFamilies says how it is decided), or null while one it
 * needs is missing: the noisy pass, and when that beats the first, the plain one.
 *
 * @param {ReturnType<typeof scanPass>} first
 * @param {ReturnType<typeof scanPass>|null} [noisy]
 * @param {ReturnType<typeof scanPass>|null} [plain]
 * @returns {{pass: 'first'|'noisy'|'plain', switched: boolean, restored: boolean, exact?: number, found?: number,
 *            explained?: number[]}|null}  as scanFamilies' result, with the pass in place of its images
 */
export function scanChoice(first, noisy = null, plain = null) {
    if (!first || !noisy)
        return null;
    const exact = fittable(first);
    const found = fittable(noisy);
    if (found < exact || (found === exact && layered(noisy) <= layered(first)))
        return { pass: 'first', switched: false, restored: false };
    if (!plain)
        return null;
    // the noisy scan as decoded, in its place if it finds as many families holding more of the ink
    const explained = [inkExplained(noisy), fittable(plain) === found ? inkExplained(plain) : 0];
    const asDecoded = explained[1] >= explained[0] + EXPLAINED_MARGIN;
    return { pass: asDecoded ? 'plain' : 'noisy', switched: true, restored: !asDecoded, exact, found, explained };
}

/**
 * Text lines and legend markers, which no dot of a family lies in (annotations.js). They are read on the image as
 * analyzed, not a family's virtual one, against the family's radius.
 *
 * @param {RgbaImage} work  the image as analyzed
 * @param {number} radius  px
 * @returns {number[][]}  boxes [x0, y0, x1, y1) px
 */
export function excludedBoxes(work, radius) {
    const { text, legend } = annotationBoxes(work, backgroundColors(work)[0], radius);
    return [...text, ...legend];
}

/**
 * The edges at which the plot clips each family's dots: the axis lines and their far ends (axes.js clipEdges), where
 * a family's coverage, or all the families' together, is cut straight (layers.js plotClips).
 *
 * @param {Axes} axes  axes.js detectAxes' result
 * @param {{D: ArrayLike<number>|undefined, radius: number|undefined}[]} families  every family of the image: its
 *   coverage or count image and the radius in effect, px
 * @param {number} width  px, the image's
 * @param {number} height
 * @returns {ClipEdge[][]}  per family, its clip edges, each with `cut`
 */
export function familyClips(axes, families, width, height) {
    return plotClips(families, width, height, clipEdges(axes));
}

/**
 * What layers.js buildMask is told to mask around a family, besides other ink: what lies beyond the axes, the edges
 * the plot clips its dots at, and the boxes to leave out.
 *
 * @param {Axes} axes  axes.js detectAxes' result
 * @param {number[][]} exclude  boxes [x0, y0, x1, y1) px (excludedBoxes)
 * @param {ClipEdge[]} [clips]  the family's clip edges (familyClips); without them the mask reads the cuts from the
 *   family's own coverage alone
 * @param {Uint8Array|null} [strokes]  the pixels of a stroke in the page's color around the dots (stroke.js
 *   pageStroke's mask)
 * @returns {{bounds: {left: number|null, right: number|null, top: number|null, bottom: number|null},
 *            clips: ClipEdge[], exclude: number[][], strokes: Uint8Array|null}}  bounds: px, the plot area's sides
 *   (axes.js plotBounds)
 */
export function maskOptions(axes, exclude, clips = clipEdges(axes), strokes = null) {
    return { bounds: plotBounds(axes), clips, exclude, strokes };
}

/**
 * What fit.js fitDots needs for one family.
 *
 * @param {RgbaImage} image  the image the family is fitted on (its estimate's own, when it has one)
 * @param {Estimate} est  the family's estimate
 * @param {Uint8Array} mask  buildMask's
 * @param {import('./render.js').DotStyle} [style]  the style to fit with, when it isn't the estimate's (the user's
 *   radius, α or blur)
 * @returns {import('./fit.js').FitInput}
 */
export function fitInput(image, est, mask, style = est.style) {
    return { image, style, line: est.familyMeasure.line, mask, D: est.D, imgT: est.fitT, base: est.base, fillPix: est.fillPix, seeds: est.seeds };
}

/**
 * Each fitted dot's fill color, for the families whose dots are fitted together and told apart afterwards: outlined
 * dots of a few fill colors, fitted as one family of rings (outline.js dotFamilies), and a palette's dots, whose
 * colors are read from the fitted dots themselves (colormap.js paletteColors, paletteFamilies).
 *
 * @param {RgbaImage} work  the image as analyzed
 * @param {Estimate} est  the family's estimate
 * @param {{x: number, y: number}[]} dots  px
 * @param {number} radius  px, the fit's
 * @returns {{colors: number[][], which: {family: number, sure: boolean, page?: boolean}[]}|null}  the fill colors
 *   (0–255) and, per dot, its color's index, whether enough of its fill shows to be sure, and whether its inside is
 *   the page (outline.js dotFamilies: no dot, unless placed by hand); null for a family of one color, or when no
 *   color could be read
 */
export function dotFills(work, est, dots, radius) {
    const colors = est.palette ? paletteColors(work, dots, radius, est.background.color) : est.fillFamilies;
    if (!colors?.length)
        return null;
    const which = est.palette ? paletteFamilies(work, dots, radius, colors)
        : dotFamilies(work, dots, colors, radius, radius * (1 + est.style.ring.inner) / 2, est.background.color);
    return { colors, which };
}

/**
 * Every dot family of an image, scanned, masked and fitted as the app does it with nothing changed by hand:
 * overlays divided out, translucent families on their own images, what lies beyond the axes and in text and
 * legends masked. A PNG with JPEG noise is tried with noisy color matching (scanFamilies).
 *
 * A family told apart by fill color after the fit (dotFills) gives one result per color, so that scoring by group
 * checks the colors: each has the dots of that color (`familySure`: enough of the fill showed), the color as its
 * style's, and `fill`, the color's index.
 *
 * @param {RgbaImage} source  the image as decoded
 * @param {boolean} [jpeg]  a JPEG file
 * @param {object} [fitOpts]  fit.js fitDots' options (fewerDoubles)
 * @returns {{est: Estimate, layers: object, fit: import('./fit.js').FitResult, jpegAuto: boolean, fill?: number}[]}
 *   per family: its estimate, layers.js buildMask's result (classes, thin, mask, stats) and fit.js fitDots';
 *   jpegAuto: noisy color matching was turned on for the JPEG noise; fill: its color's index, for a family told
 *   apart by fill color
 * @throws {Error} when a family has no style to fit with (its notes say why)
 */
export function extractAll(source, jpeg = false, fitOpts = {}) {
    // The axes are the image's as decoded, as in the app, where they are found before the scan and carry the tick
    // values the user types. Read on the image as analyzed instead, the plot's sides moved by up to 0.08 px on six
    // PNGs with JPEG noise, and no dot of any test image changed.
    const axes = detectAxes(source);
    const { work, prepared, switched } = scanFamilies(source, { jpeg, tryNoisy: !jpeg && jpegNoise(source).likely, bounds: plotBounds(axes) });
    const missing = prepared.estimates.find(e => !e.style);
    if (missing)
        throw new Error(missing.notes.join(' '));
    const clips = familyClips(axes, prepared.estimates.map(e => ({ D: e.D, radius: e.style.radius })), work.width, work.height);
    const stroke = pageStroke(work, prepared.estimates);
    return prepared.estimates.flatMap((est, k) => {
        const layers = buildMask(est.image, est, maskOptions(axes, excludedBoxes(work, est.style.radius), clips[k], stroke.mask));
        const fit = fitDots(fitInput(est.image, est, layers.mask), fitOpts);
        return byFill(work, { est, layers, fit });
    }).map(r => ({ ...r, jpegAuto: switched }));
}

// a family's result as one per fill color, when its dots are told apart by color (extractAll); dots that are the
// page inside are dropped
function byFill(work, res) {
    const fills = dotFills(work, res.est, res.fit.dots, res.fit.radius);
    if (!fills)
        return [res];
    const { colors, which } = fills;
    return colors.map((color, k) => ({
        ...res,
        est: { ...res.est, fillFamilies: colors, style: { ...res.est.style, color } },
        fit: { ...res.fit, dots: res.fit.dots.filter((_, i) => which[i].family === k && !which[i].page).map(d => ({ ...d, familySure: which[res.fit.dots.indexOf(d)].sure })) },
        fill: k,
    }));
}
