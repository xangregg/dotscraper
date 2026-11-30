import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readImage } from '../tools/png.mjs';
import { readTruthCsv, truthPixelsByTicks } from '../tools/truth-csv.mjs';
import { detectAxes } from '../src/core/axes.js';
import { laneRow } from '../tools/bench.mjs';
import { pixelCoverage } from '../src/core/render.js';
import { outlinedTwins } from '../src/core/twins.js';
import { estimateFamilies } from '../src/core/families.js';
import { extractAll } from '../src/core/extract.js';
import { matchDots } from '../src/core/metrics.js';

const W = 260;
const H = 170;
const WHITE = [255, 255, 255];
const RED = [235, 15, 15];
const GRAY = [154, 154, 154]; // on the line from white to black, as the outline: plain dots' rims read as faint rings
const BLACK = [0, 0, 0];
const R = 9; // px, the plain dots' radius, on which the twins' outline is stroked
const FILL = 5.5; // px, a twin's fill inside its outline
const OUTER = 12.5; // px, the outline's outer edge
const PLAIN = [[20, 20], [45, 22], [70, 18], [22, 60], [60, 55], [95, 50], [25, 100], [55, 95], [90, 100], [30, 140], [65, 145], [100, 135], [81, 135]];
const TWINS = [[150, 30], [200, 35], [150, 85], [195, 100], [208, 116], [160, 140]];
// black marks over plain dots, as a box plot's crosses and whisker dashes: [x0, y0, x1, y1) px
const MARKS = [[50, 54, 70, 57], [58, 47, 61, 63], [84, 99, 97, 102], [41, 85, 44, 105]];
const POSITION_TOL = 0.5; // px
const D3 = new URL('../bench-d3/', import.meta.url).pathname;

// Plain red dots, black marks over some of them, then the twins: a black disc to OUTER and a red one to FILL, each
// composited by its exact area coverage on white
function twinImage(twins = TWINS, fill = RED) {
    const img = new Float32Array(3 * W * H);
    for (let p = 0; p < W * H; p++)
        img.set(WHITE, 3 * p);
    const disc = (cx, cy, r, color) => {
        for (let y = Math.max(0, Math.floor(cy - r - 1)); y < Math.min(H, Math.ceil(cy + r + 1)); y++) {
            for (let x = Math.max(0, Math.floor(cx - r - 1)); x < Math.min(W, Math.ceil(cx + r + 1)); x++) {
                const a = pixelCoverage(cx, cy, r, x, y);
                for (let ch = 0; ch < 3; ch++)
                    img[3 * (y * W + x) + ch] = (1 - a) * img[3 * (y * W + x) + ch] + a * color[ch];
            }
        }
    };
    for (const [x, y] of PLAIN)
        disc(x + 0.3, y + 0.6, R, fill);
    for (const [x0, y0, x1, y1] of MARKS) {
        for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++)
                img.set(BLACK, 3 * (y * W + x));
        }
    }
    for (const [x, y] of twins) {
        disc(x + 0.3, y + 0.6, OUTER, BLACK);
        disc(x + 0.3, y + 0.6, FILL, fill);
    }
    const data = new Uint8ClampedArray(4 * W * H);
    for (let p = 0; p < W * H; p++) {
        for (let ch = 0; ch < 3; ch++)
            data[4 * p + ch] = Math.round(img[3 * p + ch]);
        data[4 * p + 3] = 255;
    }
    return { width: W, height: H, data };
}

const at = list => list.map(([x, y]) => ({ x: x + 0.3, y: y + 0.6 }));

test('outlined twins: the red dots in thick black rings, not the plain ones under black crosses and dashes', () => {
    const found = outlinedTwins(twinImage(), RED, R, [WHITE], []);
    assert.ok(found, 'twins found');
    const m = matchDots(at(TWINS), found.centers, POSITION_TOL + 1);
    // (the centers are the fills' centroids: the lower of the overlapping pair is cut by the upper's ring)
    assert.equal(m.pairs.length, TWINS.length, `centers ${found.centers.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ')}`);
    assert.equal(found.centers.length, TWINS.length);
    assert.ok(found.reading.ring.radius > R && found.reading.ring.radius < OUTER + 1, `ring radius ${found.reading.ring.radius}`);
});

test('outlined twins: one is enough with a sibling\'s ring, two without', () => {
    const image = twinImage([TWINS[0]]);
    assert.equal(outlinedTwins(image, RED, R, [WHITE], []), null);
    const ring = outlinedTwins(twinImage(), RED, R, [WHITE], []).reading.ring;
    const found = outlinedTwins(image, RED, R, [WHITE], [], { ring });
    assert.equal(found?.centers.length, 1);
});

test('outlined twins: none without outlined dots', () => {
    assert.equal(outlinedTwins(twinImage([]), RED, R, [WHITE], []), null);
});

for (const [name, fill] of [['red', RED], ['gray', GRAY]]) {
    test(`outlined twins are a family of their own, fitted by their rings, and the plain family leaves them out (${name})`, () => {
        const image = twinImage(TWINS, fill);
        const { estimates } = estimateFamilies(image);
        const twin = estimates.find(e => e.familyMeasure?.twinOf);
        const plain = estimates.find(e => e.style && !e.familyMeasure?.twinOf);
        assert.ok(twin, `families: ${estimates.map(e => e.style?.color?.join(',')).join(' ')}`);
        assert.ok(plain.ceded, 'the plain family cedes the twins');
        const results = extractAll(image);
        const twinDots = results.find(r => r.est.familyMeasure.twinOf).fit.dots;
        const plainDots = results.find(r => !r.est.familyMeasure.twinOf).fit.dots;
        const t = matchDots(at(TWINS), twinDots, R / 2);
        assert.equal(t.pairs.length, TWINS.length, `twins at ${twinDots.map(d => `${d.x.toFixed(1)},${d.y.toFixed(1)}`).join(' ')}`);
        assert.equal(twinDots.length, TWINS.length);
        assert.ok(Math.max(...t.pairs.map(p => p.d)) <= POSITION_TOL, `twin errors ${t.pairs.map(p => p.d.toFixed(2)).join(' ')}`);
        // no plain dot on a twin, and the plain dots found
        assert.equal(matchDots(at(TWINS), plainDots, R / 2).pairs.length, 0);
        assert.equal(matchDots(at(PLAIN), plainDots, R / 2).pairs.length, PLAIN.length, `plain at ${plainDots.map(d => `${d.x.toFixed(1)},${d.y.toFixed(1)}`).join(' ')}`);
    });
}

test('regression: bench-d3 swarm-box-ringed, outliers in thick black rings are each lane\'s twin family', { skip: !existsSync(`${D3}swarm-box-ringed.png`) && 'bench-d3 absent' }, () => {
    // before: the 7 outliers (fill 4 px of 7 inside 6 px rings) were missed, or 3 gray ones whose two touching rings
    // left one apart, too few to measure their ring without the red and blue twins' (R 0.960, then 0.980)
    const image = readImage(`${D3}swarm-box-ringed.png`);
    const px = truthPixelsByTicks(readTruthCsv(`${D3}swarm-box-ringed.csv`), detectAxes(image));
    const results = extractAll(image);
    assert.equal(results.filter(r => r.est.familyMeasure.twinOf).length, 3);
    const r = laneRow('swarm-box-ringed', px.dots, px.laneCenters, results, 0);
    assert.ok(r.recall === 1 && r.precision === 1, `P ${r.precision} R ${r.recall} (${r.found} found)`);
});
