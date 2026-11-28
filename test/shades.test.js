import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { synthGraph } from '../src/core/synth.js';
import { estimateFamilies } from '../src/core/families.js';
import { extractAll } from '../src/core/extract.js';
import { createDotModel, solidImage, toRgba } from '../src/core/render.js';
import { readImage } from '../tools/png.mjs';
import { readTruthJson } from '../tools/truth-json.mjs';
import { matchDots } from '../src/core/metrics.js';

const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b} ± ${tol}`);
const xy = dots => JSON.stringify(dots.map(d => [Math.round(d.x), Math.round(d.y)]));

// bread1's scene, drawn: grey15 and black dots at α 0.6 over ggplot2's gray panel, a box's outline (72, two grey15
// dots) under both, a blue box under some of the black dots, text in the axis title's gray (85) and small marks in
// the black dots' (92). The scan finds grey15 by setting aside the colors on its line whose levels don't nest
// (style.js nestedLevels), which starts only from a plausible reading and judges a color by 20 pieces or more: as in
// bread1, 116, 92 and 85 make one (85 at α 0.79), where 116, 92 and 70 alone don't, and the marks give 92 its pieces
const GREY = [40, 40, 40];
const BLACK = [0, 0, 0];
const R = 10;
const GREYS = [[30, 30], [80, 25], [140, 35], [40, 80], [100, 75], [112, 79], [50, 125], [62, 128], [140, 120], [150, 160], [40, 170], [100, 210]];
const BLACKS = [[230, 40], [300, 30], [250, 100], [200, 160], [260, 158], [320, 160], [255, 205], [267, 209], [315, 213]];

function twoShades() {
    const { image } = synthGraph({
        width: 360, height: 330, background: [229, 229, 229], blur: 0.3,
        gridlines: [
            { points: [[230, 210], [340, 210]], width: 40, color: [69, 134, 172] },
            { points: [[20, 160], [340, 160]], width: 5, color: [72, 72, 72] },
        ],
        families: [
            { color: GREY, alpha: 0.6, radius: R, points: GREYS.map(([x, y]) => ({ x, y })) },
            { color: BLACK, alpha: 0.6, radius: R, points: BLACKS.map(([x, y]) => ({ x, y })) },
        ],
    });
    const rect = (x0, y0, w, h, v) => {
        for (let y = y0; y < y0 + h; y++) {
            for (let x = x0; x < x0 + w; x++)
                image.data.set([v, v, v], 4 * (y * image.width + x));
        }
    };
    for (let s = 0; s < 14; s++) {
        rect(20 + 24 * s, 260, 5, 60, 85);
        rect(20 + 24 * s, 288, 16, 5, 85);
        rect(22 + 24 * s, 238, 12, 12, 92);
    }
    for (let s = 0; s < 8; s++)
        rect(180 + 22 * s, 8, 12, 12, 92);
    return image;
}

test('black dots on grey15\'s color line, at its α, are a family of their own: each fitted once, with its own dots', () => {
    // before (bench-pmc bread1): one family, grey15; a black dot (92 over the panel) read as 1.52 grey15 dots and was
    // fitted as two, and over the blue box as 1.98
    const results = extractAll(twoShades());
    assert.equal(results.length, 2, results.map(r => r.est.style.color.map(Math.round)).join(' | '));
    const [grey, black] = results;
    grey.est.style.color.forEach(v => near(v, 40, 4, 'grey15'));
    black.est.style.color.forEach(v => near(v, 0, 4, 'black'));
    near(black.est.style.radius, R, 0.5, 'radius');
    for (const [r, truth] of [[grey, GREYS], [black, BLACKS]]) {
        const { dots } = r.fit;
        for (const [x, y] of truth)
            assert.ok(dots.some(d => Math.hypot(d.x - x, d.y - y) <= 1.5), `dot at ${x}, ${y}: ${xy(dots)}`);
        assert.equal(dots.length, truth.length, xy(dots));
    }
});

test('marks and text in other grays of a family\'s line, at no dot\'s shape, are no second shade', () => {
    // style.test.js's scene of bread1's colors: squares of 92 and glyph strokes of 85 on grey15's line
    const W = 520;
    const H = 280;
    const model = createDotModel(solidImage(W, H, [229, 229, 229]), { color: GREY, alpha: 0.6, radius: R });
    const dots = [];
    for (let k = 0; k < 8; k++)
        dots.push({ x: 30 + 60 * k, y: 30 }, { x: 30 + 60 * k, y: 80 }, { x: 42 + 60 * k, y: 84 });
    model.addAll(dots);
    const im = model.image;
    const rect = (x0, y0, w, h, v) => {
        for (let y = y0; y < y0 + h; y++) {
            for (let x = x0; x < x0 + w; x++)
                im.data.set([v, v, v], 3 * (y * W + x));
        }
    };
    for (let s = 0; s < 20; s++) {
        rect(20 + 24 * s, 150, 5, 60, 85);
        rect(20 + 24 * s, 178, 16, 5, 85);
        rect(22 + 24 * s, 240, 12, 12, 92);
    }
    const { estimates } = estimateFamilies(toRgba(im));
    assert.equal(estimates.length, 1, estimates.map(e => e.style?.color.map(Math.round)).join(' | '));
    assert.ok(!estimates[0].ceded);
});

const BREAD1 = new URL('../bench-pmc/bread1-10.1128-jcm.01578-22.png', import.meta.url).pathname;
const BREAD1_TRUTH = new URL('../bench-pmc/truth/bread1-10.1128-jcm.01578-22.json', import.meta.url).pathname;

test('regression: bread1, its black dots fitted once each as a family of their own', { skip: !(existsSync(BREAD1) && existsSync(BREAD1_TRUTH)) && 'bench-pmc bread1 absent' }, () => {
    // before: 39 found for 24, all matched, 15 extras (P 0.615), 12 of them doubles of black dots
    const results = extractAll(readImage(BREAD1));
    assert.equal(results.length, 2);
    const truth = readTruthJson(BREAD1_TRUTH).dots;
    const found = results.flatMap(r => r.fit.dots);
    const m = matchDots(truth, found, 4);
    assert.equal(m.missed.length, 0, `${m.missed.length} missed`);
    assert.ok(m.extra.length <= 5, `${m.extra.length} extras: ${xy(m.extra.map(j => found[j]))}`);
});
