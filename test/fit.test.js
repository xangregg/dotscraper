import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRng } from '../src/core/rng.js';
import { houghCenters, fitDots, refitNear, flagClose, createFit, suppressNear, discOverlap } from '../src/core/fit.js';
import { estimateStyle } from '../src/core/style.js';
import { createOutlineModel } from '../src/core/outline.js';
import { buildMask } from '../src/core/layers.js';
import { synthGraph, scatterPoints } from '../src/core/synth.js';
import { matchDots } from '../src/core/metrics.js';
import { existsSync } from 'node:fs';
import { readImage } from '../tools/png.mjs';
import { extractAll, fitInput } from '../src/core/extract.js';
import { estimateFamilies } from '../src/core/families.js';
import jpeg from 'jpeg-js';
import { detectAxes } from '../src/core/axes.js';
import { readTruthCsv, truthPixelsByTicks } from '../tools/truth-csv.mjs';

const GREEN = [50, 161, 73];

function prepare(spec) {
    const { image, truth } = synthGraph(spec);
    const est = estimateStyle(image);
    const layers = buildMask(image, est);
    const input = { image, style: est.style, line: est.familyMeasure.line, mask: layers.mask, D: est.D, imgT: est.fitT };
    return { image, truth, est, layers, input };
}

function spec(points, extra = {}) {
    return {
        width: 220, height: 180, background: [255, 255, 255], blur: 0.7,
        families: [{ color: GREEN, alpha: 0.3, radius: 12, points }], ...extra,
    };
}

test('Hough centers of separate dots are within 0.3 px, one per dot', () => {
    const points = [{ x: 40.3, y: 50.7 }, { x: 110.8, y: 60.2 }, { x: 170.1, y: 130.6 }, { x: 70.5, y: 140.4 }];
    const { est, layers, image } = prepare(spec(points));
    const weight = layers.mask.map(m => 1 - m);
    const found = houghCenters(est.D, weight, image.width, image.height, est.style.radius);
    assert.equal(found.length, 4);
    const m = matchDots(points, found, 3);
    assert.equal(m.recall, 1);
    assert.ok(m.rmse < 0.3, `rmse ${m.rmse}`);
    for (const f of found)
        assert.ok(f.arc > 0.8, `arc ${f.arc}`);
});

test('a cluster with a coincident pair and a near-coincident pair is counted exactly', () => {
    const points = [
        { x: 80, y: 80 }, { x: 80, y: 80 }, // coincident: only the doubled color shows there are two
        { x: 95.3, y: 88.1 }, { x: 96.8, y: 87.2 }, // 1.7 px apart
        { x: 70.2, y: 100.4 }, { x: 140.5, y: 70.3 },
    ];
    const { input, truth } = prepare(spec(points));
    const res = fitDots(input);
    const m = matchDots(truth, res.dots, 6);
    assert.equal(res.dots.length, 6);
    assert.equal(m.recall, 1);
    assert.ok(m.rmse < 1, `rmse ${m.rmse}`);
});

test('regression: a dot missing from a stack 6 deep is born (births count in local level steps)', () => {
    // six dots within 3 px: the sixth changes the color only (1 − α)^5 ≈ 0.17 as much as the first; normalizing
    // the birth residual by the first step once left such dots unfound
    const rng = createRng(21);
    const points = Array.from({ length: 6 }, () => ({ x: 110 + 3 * rng.uniform(), y: 90 + 3 * rng.uniform() }));
    points.push({ x: 40, y: 40 }, { x: 50, y: 45 }); // a pair, so the levels are measured
    points.push({ x: 180, y: 140 }); // an isolated dot, so the radius is
    const { input } = prepare(spec(points));
    const res = fitDots(input);
    const inStack = res.dots.filter(d => Math.hypot(d.x - 111.5, d.y - 91.5) < 6);
    assert.equal(inStack.length, 6);
});

test('onStep reports the candidates, each sweep, each birth and each round, and changes nothing', () => {
    // the stack 6 deep of the test above: some of its dots are found only by births
    const rng = createRng(21);
    const points = Array.from({ length: 6 }, () => ({ x: 110 + 3 * rng.uniform(), y: 90 + 3 * rng.uniform() }));
    points.push({ x: 40, y: 40 }, { x: 50, y: 45 }, { x: 180, y: 140 });
    const { input } = prepare(spec(points));
    const steps = [];
    const res = fitDots(input, { onStep: s => steps.push(s) });
    const plain = fitDots(input);
    assert.deepEqual(res.dots.map(d => [d.x, d.y]), plain.dots.map(d => [d.x, d.y]));
    assert.equal(steps[0].kind, 'candidates');
    assert.equal(steps[0].dots.length, res.log.find(e => e.stage === 'candidates').dots);
    const born = res.log.filter(e => e.stage === 'round' || e.stage === 'radius').reduce((a, e) => a + e.born, 0);
    const births = steps.filter(s => s.kind === 'birth');
    assert.ok(born > 0, 'no births to report');
    assert.equal(births.length, born);
    for (const b of births)
        assert.ok(b.dots.some(d => d.id === b.site.id), `birth ${b.site.id} not among its step's dots`);
    assert.equal(steps.filter(s => s.kind === 'round').length, res.log.filter(e => e.stage === 'round').length);
    assert.ok(steps.some(s => s.kind === 'sweep'));
});

test('the radius refit corrects a radius set 0.5 px too large', () => {
    const rng = createRng(22);
    const points = scatterPoints(rng, { n: 12, box: [20, 20, 200, 160] });
    const { input } = prepare(spec(points));
    const res = fitDots({ ...input, style: { ...input.style, radius: input.style.radius + 0.5 } });
    assert.ok(Math.abs(res.radius - 12) < 0.05, `radius ${res.radius}`);
});

test('a dot mostly under an opaque line is flagged hidden; open dots are not flagged', () => {
    // an isolated dot (radius) and an overlapping pair (levels) besides the hidden one
    const points = [{ x: 60, y: 90 }, { x: 150, y: 40 }, { x: 140, y: 140 }, { x: 155, y: 145 }];
    // a 10 px line (masked 15 px with its growth) leaves about a third of the dot at (60, 90) visible; a 16 px line
    // leaves 12 of its 448 px, too little evidence for any dot, so that one is rightly not found
    const { input } = prepare(spec(points, { lines: [{ points: [[0, 90], [220, 90]], width: 10, color: [0, 0, 0] }] }));
    const res = fitDots(input);
    const under = res.dots.find(d => Math.hypot(d.x - 60, d.y - 90) < 3);
    assert.ok(under, 'the hidden dot is found');
    assert.ok(under.flags.includes('hidden'));
    for (const d of res.dots.filter(d => d !== under))
        assert.deepEqual(d.flags, []);
    for (const d of res.dots)
        assert.ok(d.seX > 0 && d.seX < 0.5 && d.seY > 0 && d.seY < 0.5, `se ${d.seX}, ${d.seY}`);
});

// separate dots, enough for a family that never overlaps (an opaque one: at least 4 whole dots)
const SEPARATE = [{ x: 30, y: 30 }, { x: 190, y: 30 }, { x: 30, y: 150 }, { x: 190, y: 150 }, { x: 110, y: 30 }];

test('fitDots refuses to run without a radius', () => {
    const { input } = prepare(spec(SEPARATE));
    assert.throws(() => fitDots({ ...input, style: { ...input.style, radius: null } }), /radius/);
});

test('refitNear: an added dot near another settles where the image has one; a removed one stays removed', () => {
    const points = [{ x: 60, y: 90 }, { x: 140, y: 100 }, ...SEPARATE];
    const { input } = prepare(spec(points));
    // the user clicks 4 px from the true center of a dot the fit "missed"
    const res = refitNear(input, [...points.filter(p => p.x !== 140), { x: 143, y: 97, added: true }], 143, 97);
    const moved = res.dots.find(d => Math.hypot(d.x - 140, d.y - 100) < 1);
    assert.ok(moved, `refined to ${JSON.stringify(res.dots)}`);
    assert.equal(res.dots.length, points.length);
    // the dots come back sorted by x, not in the order given: `from` says which is the new one (Add mode nudges it)
    const added = res.from.indexOf(points.length - 1);
    assert.equal(res.dots[added], moved);
    assert.notEqual(added, res.dots.length - 1);
});

test('refitNear: an added dot settles no farther than its reach from where it was put', () => {
    const points = [{ x: 60, y: 90 }, { x: 140, y: 100 }, ...SEPARATE];
    const { input } = prepare(spec(points));
    const given = [...points.filter(p => p.x !== 140), { x: 143, y: 97, added: true }];
    // the click is 5 px from the dot's center; zoomed in, the app's reach is less than that
    for (const reach of [1.5, 0.3]) {
        const res = refitNear(input, given, 143, 97, reach);
        const d = res.dots[res.from.indexOf(given.length - 1)];
        const moved = Math.hypot(d.x - 143, d.y - 97);
        assert.ok(moved <= reach + 1e-9 && moved > reach / 2, `reach ${reach}: moved ${moved}`);
        assert.ok(Math.hypot(d.x - 140, d.y - 100) < 5, 'toward the dot in the image');
    }
    // within reach, it settles on the dot as it does with no limit
    const res = refitNear(input, given, 143, 97, 8);
    assert.ok(res.dots.some(d => Math.hypot(d.x - 140, d.y - 100) < 0.2));
});

test('regression: a missing dot whose neighbors drifted into its place is born (births re-settle neighbors)', () => {
    // a pentagon of dots 9 px from (110, 90), r 12; the fit starts with one missing and the other four pulled 3 px
    // toward the gap, as a fit does while a dot is missing. Judged alone, the new dot raised the loss.
    const pts = Array.from({ length: 5 }, (_, k) => ({ x: 110 + 9 * Math.cos(2 * Math.PI * k / 5), y: 90 + 9 * Math.sin(2 * Math.PI * k / 5) }));
    const extra = [{ x: 40, y: 40 }, { x: 52, y: 44 }, { x: 190, y: 150 }]; // a pair (levels) and an isolated dot (radius)
    const { input, truth } = prepare(spec([...pts, ...extra]));
    const gap = pts[0];
    const initial = [...pts.slice(1).map(p => {
        const d = Math.hypot(gap.x - p.x, gap.y - p.y);
        return { x: p.x + 3 * (gap.x - p.x) / d, y: p.y + 3 * (gap.y - p.y) / d };
    }), ...extra];
    const res = fitDots(input, { initial, refitRadius: false });
    const m = matchDots(truth, res.dots, 3);
    assert.equal(res.dots.length, truth.length);
    assert.equal(m.recall, 1);
});

test('births keep away from failed sites, and forget the ones an accepted birth makes stale', () => {
    // one dot of the image is missing from the model; the others are in place
    const missing = { x: 120, y: 80 };
    const others = [{ x: 40, y: 40 }, { x: 52, y: 44 }, { x: 190, y: 150 }]; // a pair (levels) and an isolated dot (radius)
    const { input } = prepare(spec([missing, ...others]));
    const r = input.style.radius;
    const start = () => {
        const fit = createFit(input);
        for (const p of others)
            fit.add(p.x, p.y);
        return fit;
    };
    assert.equal(start().births([]), 1);
    // failed sites 0.4 r apart all around the missing dot: every center a box could propose is within 0.5 r of one
    const sites = [];
    for (let j = -8; j <= 8; j++) {
        for (let i = -8; i <= 8; i++)
            sites.push({ x: missing.x + 0.4 * r * i, y: missing.y + 0.4 * r * j });
    }
    const all = sites.slice();
    assert.equal(start().births(all), 0);
    assert.equal(all.length, sites.length, 'no attempt was made');
    // one failed site beside the dot: the birth comes from a center farther off, and the site, now in a changed
    // neighborhood, is forgotten
    const one = [{ x: missing.x + 0.3 * r, y: missing.y }];
    const fit = start();
    assert.equal(fit.births(one), 1);
    assert.equal(one.length, 0);
    const born = fit.dots().find(d => Math.hypot(d.x - missing.x, d.y - missing.y) < 1);
    assert.ok(born, 'the dot is where the image has it');
});

test('refitNear leaves pinned dots where the user put them and refines the others; from maps each dot back', () => {
    const points = [{ x: 85, y: 90 }, { x: 125, y: 100 }, ...SEPARATE];
    const { input } = prepare(spec(points));
    // both dots 3 px off and within reach of the edit: the pinned one was put there by hand, the other is the fit's
    const given = [{ x: 88, y: 90, pinned: true }, { x: 128, y: 100 }, ...SEPARATE];
    const res = refitNear(input, given, 105, 95);
    const at = j => res.dots[res.from.indexOf(j)];
    assert.deepEqual([at(0).x, at(0).y], [88, 90]);
    assert.ok(Math.hypot(at(1).x - 125, at(1).y - 100) < 1, `unpinned dot at ${at(1).x}, ${at(1).y}`);
    assert.deepEqual([...res.from].sort((a, b) => a - b), [...given.keys()]);
});

test('flagClose marks both dots of a pair closer than 0.175 r, and clears the flag once they part', () => {
    const r = 10; // px
    const dots = [
        { x: 50, y: 50, flags: ['weak'] },
        { x: 50.2, y: 51, flags: [] }, // 1.02 px from the first
        { x: 52.5, y: 50, flags: [] }, // 2.5 px from the first and 2.5 from the second: not close (it was at 0.35 r)
        { x: 120, y: 50, flags: ['close'] }, // stale flag, alone
    ];
    flagClose(dots, r);
    assert.deepEqual(dots.map(d => d.flags), [['weak', 'close'], ['close'], [], []]);
    // the fit's count of pairs at the merge distance takes the third
    assert.deepEqual(flagClose(dots.map(d => ({ ...d, flags: [] })), r, 0.35).map(d => d.flags.length), [1, 1, 1, 0]);
    dots[1].y = 60;
    flagClose(dots, r);
    assert.deepEqual(dots.map(d => d.flags), [['weak'], [], [], []]);
});

test('suppressNear keeps what testing every kept peak keeps: random peaks, and a lattice exactly the distance apart', () => {
    const every = (peaks, nms) => {
        const kept = [];
        for (const pk of peaks) {
            if (kept.every(k => Math.hypot(k.x - pk.x, k.y - pk.y) >= nms))
                kept.push(pk);
        }
        return kept;
    };
    const rng = createRng(5);
    for (const [width, height, n, nms] of [[200, 150, 3000, 2], [200, 150, 3000, 7.3], [64, 900, 2000, 3.1], [50, 40, 500, 60], [300, 300, 1, 2]]) {
        const peaks = Array.from({ length: n }, () => ({ x: width * rng.uniform(), y: height * rng.uniform(), v: rng.uniform() }));
        const kept = suppressNear(peaks, nms, width);
        assert.deepEqual(kept, every(peaks, nms), `${n} peaks in ${width} × ${height}, ${nms} px`);
        assert.ok(kept.length >= 1 && kept.length <= n);
    }
    // neighbors exactly nms apart are both kept (the test is "closer than"); a point between two is dropped
    const lattice = [];
    for (let j = 0; j < 20; j++) {
        for (let i = 0; i < 20; i++)
            lattice.push({ x: 0.5 + 3 * i, y: 0.5 + 3 * j });
    }
    const between = lattice.map(p => ({ x: p.x + 1.5, y: p.y }));
    const all = [...lattice, ...between];
    const kept = suppressNear(all, 3, 62);
    assert.deepEqual(kept, every(all, 3));
    assert.deepEqual(kept, lattice);
    // the order given decides: the same points, the others first, keeps the others
    assert.deepEqual(suppressNear([...between, ...lattice], 3, 62), between);
});

test('opaque outlined dots: one hidden under another at the same place goes, though its sliver of ring pays for it', () => {
    const S = 64;
    const T_BLACK = 255 * Math.sqrt(3);
    const style = { color: [0, 0, 0], alpha: 0, radius: 10, blur: 0.6, measuredLevels: 1, ring: { inner: 0.8, alpha: 1 }, layered: { fillAlpha: 1, ringT: T_BLACK } };
    const base = new Float32Array(S * S);
    // the image's rings reach 0.4 px farther out than the model's: a second dot 0.3 px off the first, under it,
    // shows a sliver of ring beyond it there
    const draw = dots => {
        const m = createOutlineModel(base, S, S, { radius: 10.4, ring: { inner: 8 / 10.4, alpha: 1 }, fillAlpha: 1, ringT: T_BLACK, blur: 0.6 });
        m.addAll(dots);
        return Float32Array.from(m.image.data);
    };
    const input = imgT => ({
        image: { width: S, height: S, data: new Uint8ClampedArray(4 * S * S) }, style, base, imgT,
        line: { B: [255, 255, 255], u: [1, 1, 1].map(v => v / Math.sqrt(3)) }, mask: new Uint8Array(S * S),
    });
    const one = createFit(input(draw([{ x: 32, y: 32 }])));
    const upper = one.add(32.2, 32, 2);
    one.add(31.9, 32, 1);
    assert.equal(one.deaths(), 1);
    assert.deepEqual(one.ids(), [upper], 'the one on top stays');
    // translucent rings and fills show a dot under another: two at one place stay
    const soft = { ...style, ring: { inner: 0.8, alpha: 0.4 }, layered: { fillAlpha: 0.75, ringT: T_BLACK } };
    const m = createOutlineModel(base, S, S, { radius: 10, ring: soft.ring, fillAlpha: 0.75, ringT: T_BLACK, blur: 0.6 });
    m.addAll([{ x: 32, y: 32, z: 1 }, { x: 32.2, y: 32, z: 2 }]);
    const tie = createFit({ ...input(Float32Array.from(m.image.data)), style: soft });
    tie.add(32, 32, 1);
    tie.add(32.2, 32, 2);
    assert.equal(tie.deaths(), 0, 'a tie under translucent rings');
    // two dots 4 px apart are two
    const two = createFit(input(draw([{ x: 30, y: 32, z: 1 }, { x: 34, y: 32, z: 2 }])));
    two.add(30, 32, 1);
    two.add(34, 32, 2);
    assert.equal(two.deaths(), 0);
});

test('outlined dots of a few fills: a dot whose ring is hidden but for slivers is born where its fill shows', () => {
    // before: mitochondria's swarms kept patches of fill no dot covered, their dots' rings too hidden for ringCenters
    const S = 72;
    const C = 36;
    const T_BLACK = 255 * Math.sqrt(3);
    const style = { color: [0, 0, 0], alpha: 0, radius: 10, blur: 0.6, measuredLevels: 1, ring: { inner: 0.85, alpha: 1 }, layered: { fillAlpha: 1, ringT: T_BLACK } };
    const base = new Float32Array(S * S);
    // four dots over the hidden one, 14.5 px from it on the diagonals: its ring shows in 3° slivers between them,
    // and 68 px of its fill in the middle
    const tops = [0, 1, 2, 3].map(k => ({ x: C + 14.5 * Math.cos(Math.PI * (k + 0.5) / 2), y: C + 14.5 * Math.sin(Math.PI * (k + 0.5) / 2), z: k + 2 }));
    const m = createOutlineModel(base, S, S, { radius: 10, ring: style.ring, fillAlpha: 1, ringT: T_BLACK, blur: 0.6 });
    m.addAll([{ x: C, y: C, z: 1 }, ...tops]);
    const imgT = Float32Array.from(m.image.data);
    // fill: inside a dot and not ring
    const fillPix = new Uint8Array(S * S);
    for (let y = 0; y < S; y++) {
        for (let x = 0; x < S; x++) {
            const inside = [{ x: C, y: C }, ...tops].some(d => Math.hypot(x + 0.5 - d.x, y + 0.5 - d.y) < 10);
            fillPix[y * S + x] = inside && imgT[y * S + x] < 0.1 * T_BLACK ? 1 : 0;
        }
    }
    const fitWith = fp => {
        const fit = createFit({
            image: { width: S, height: S, data: new Uint8ClampedArray(4 * S * S) }, style, base, imgT, fillPix: fp,
            D: Float32Array.from(imgT, v => v / T_BLACK), line: { B: [255, 255, 255], u: [1, 1, 1].map(v => v / Math.sqrt(3)) },
            mask: new Uint8Array(S * S),
        });
        for (const t of tops)
            fit.add(t.x, t.y, t.z);
        fit.births([]);
        return fit.dots();
    };
    assert.equal(fitWith(undefined).length, 4, 'the rings alone show too little of it');
    const dots = fitWith(fillPix);
    assert.equal(dots.length, 5);
    const born = dots.find(d => Math.hypot(d.x - C, d.y - C) < 1);
    assert.ok(born, `dots ${dots.map(d => `${d.x.toFixed(1)},${d.y.toFixed(1)}`)}`);
});

test('regression: opaque dots in a JPEG, larger and softer than the model, aren\'t doubled (tegner, reward)', () => {
    // half the dots 0.6 px larger than the others, blurred and saved as a JPEG: a second dot a few tenths of a radius
    // from the first fills the edge the model's disc misses, and paid for itself (8 of 18 here)
    const color = [56, 98, 180];
    const small = [];
    const big = [];
    for (let k = 0; k < 18; k++)
        (k % 2 ? big : small).push({ x: 30 + (k % 6) * 55 + 0.37 * k, y: 30 + Math.floor(k / 6) * 55 + 0.21 * k });
    const { image: png, truth } = synthGraph({
        width: 360, height: 200, background: [255, 255, 255], blur: 1.2, noise: 1, seed: 3,
        families: [{ color, alpha: 1, radius: 10, points: small }, { color, alpha: 1, radius: 10.6, points: big }],
    });
    const jpg = jpeg.decode(jpeg.encode({ width: png.width, height: png.height, data: Buffer.from(png.data) }, 30).data, { useTArray: true });
    const image = { width: jpg.width, height: jpg.height, data: new Uint8ClampedArray(jpg.data) };
    const [fam] = extractAll(image, true);
    const m = matchDots(truth, fam.fit.dots, 3);
    assert.ok(m.extra.length === 0 && m.missed.length === 0, `extra ${m.extra.length}, missed ${m.missed.length}`);
    // the pass itself: a pair 0.1 r apart becomes one between them; a pair 0.4 r apart and a pinned pair stay
    const r = fam.fit.radius;
    const fit = createFit(fitInput(fam.est.image, fam.est, fam.layers.mask, { ...fam.est.style, radius: r }));
    const [a, b, c] = small;
    for (const t of truth.filter(t => ![a, b, c].some(p => p.x === t.x && p.y === t.y)))
        fit.add(t.x, t.y);
    fit.add(a.x - 0.05 * r, a.y);
    fit.add(a.x + 0.05 * r, a.y);
    fit.add(b.x - 0.2 * r, b.y);
    fit.add(b.x + 0.2 * r, b.y);
    fit.pin(fit.add(c.x - 0.05 * r, c.y));
    fit.pin(fit.add(c.x + 0.05 * r, c.y));
    assert.equal(fit.mergeCoincident(), 1);
    const near = p => fit.dots().filter(d => Math.hypot(d.x - p.x, d.y - p.y) < 0.5 * r);
    assert.equal(near(a).length, 1);
    assert.ok(Math.hypot(near(a)[0].x - a.x, near(a)[0].y - a.y) < 1, 'merged where the dot is');
    assert.equal(near(b).length, 2);
    assert.equal(near(c).length, 2);
    // a sharp PNG fits each dot closely, so real pairs 0.15 r apart, which a second dot explains far better than
    // a dot's typical misfit, stay two
    const pts = [];
    for (let k = 0; k < 12; k++)
        pts.push({ x: 30 + (k % 6) * 55 + 0.37 * k, y: 40 + Math.floor(k / 6) * 80 + 0.21 * k });
    const ties = [pts[2], pts[7], pts[9]].map(p => ({ x: p.x + 1.5, y: p.y + 0.3 }));
    const sharp = synthGraph({
        width: 360, height: 200, background: [255, 255, 255], blur: 0.4, noise: 0.5, seed: 5,
        families: [{ color, alpha: 1, radius: 10, points: [...pts, ...ties] }],
    });
    const t = matchDots(sharp.truth, extractAll(sharp.image)[0].fit.dots, 1);
    assert.ok(t.missed.length === 0 && t.extra.length === 0, `near-ties: missed ${t.missed.length}, extra ${t.extra.length}`);
});

test('fewerDoubles: dots on a dashed line of their color, unmasked, aren\'t doubled by the dashes; a pair 1.25 r apart stays two', () => {
    // the dashes 10 px wide, as in prot-cath-chris before its dashes were masked: a second dot beside a dot on the
    // line explains a dash; the mask is left empty here so that only the fit can tell
    const color = [8, 157, 131];
    const [x0, y0, x1, y1] = [30, 210, 370, 70];
    const len = Math.hypot(x1 - x0, y1 - y0);
    const ux = (x1 - x0) / len;
    const uy = (y1 - y0) / len;
    const loose = [[40, 40], [110, 30], [190, 45], [60, 110], [300, 200], [360, 180], [250, 230], [140, 235], [330, 25], [395, 120], [60, 170], [72, 170]];
    const on = [75, 141, 200, 265].map(a => [x0 + a * ux, y0 + a * uy]);
    const { image } = synthGraph({
        width: 420, height: 260, background: [255, 255, 255], blur: 0.3,
        families: [{ color, alpha: 1, radius: 9.6, points: [...loose, ...on].map(([x, y]) => ({ x, y })) }],
    });
    const { width, height, data } = image;
    const inDash = (x, y) => {
        const a = (x - x0) * ux + (y - y0) * uy;
        return a >= 0 && a <= len && Math.abs(-(x - x0) * uy + (y - y0) * ux) <= 5 && a % 32 < 18;
    };
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            let c = 0;
            for (let s = 0; s < 16; s++)
                c += inDash(x + (s % 4 + 0.5) / 4, y + (Math.floor(s / 4) + 0.5) / 4) ? 1 / 16 : 0;
            for (let ch = 0; ch < 3; ch++)
                data[4 * (y * width + x) + ch] = Math.round(data[4 * (y * width + x) + ch] * (1 - c) + color[ch] * c);
        }
    }
    const est = estimateStyle(image);
    const input = { image, style: est.style, line: est.familyMeasure.line, mask: new Uint8Array(width * height), D: est.D, imgT: est.fitT };
    const doubled = fit => on.filter(([x, y]) => fit.dots.filter(d => Math.hypot(d.x - x, d.y - y) < 12).length > 1).length;
    assert.ok(doubled(fitDots(input)) >= 1, 'without it, a dot on the line is doubled');
    const fewer = fitDots(input, { fewerDoubles: true });
    assert.equal(doubled(fewer), 0, 'with it, none');
    for (const [x, y] of [...loose, ...on])
        assert.ok(fewer.dots.some(d => Math.hypot(d.x - x, d.y - y) <= 1.5), `dot at ${x.toFixed(1)}, ${y.toFixed(1)}`);
});

test('discOverlap: the shared share of two equal discs, by brute force on a grid', () => {
    for (const u of [0, 0.3, 1, 1.5, 1.99, 2, 3]) {
        let shared = 0;
        let inside = 0;
        const N = 400;
        for (let j = 0; j < N; j++) {
            for (let i = 0; i < N; i++) {
                const x = -1 + 2 * (i + 0.5) / N;
                const y = -1 + 2 * (j + 0.5) / N;
                if (x * x + y * y <= 1) {
                    inside++;
                    shared += (x - u) ** 2 + y * y <= 1 ? 1 : 0;
                }
            }
        }
        assert.ok(Math.abs(discOverlap(u) - shared / inside) < 0.003, `u ${u}: ${discOverlap(u)} vs ${shared / inside}`);
    }
});

const R2 = new URL('../bench-r2/', import.meta.url).pathname;

test('regression: bench-r2 gg-overlap, opaque dots settled between two places are relocated', { skip: !existsSync(R2 + 'gg-overlap.png') && 'bench-r2 absent' }, () => {
    // before: 3 dots 4-6 px from any truth (150.8,362.9; 261.4,302.6; 362.3,234.4), unflagged, the page showing
    // inside them, and one 2.3 px off (153.1,372.6); compass steps couldn't leave those places, refinement or not
    const image = readImage(R2 + 'gg-overlap.png');
    const truth = truthPixelsByTicks(readTruthCsv(R2 + 'gg-overlap.csv'), detectAxes(image)).dots;
    const [{ fit }] = extractAll(image);
    const m = matchDots(truth, fit.dots, 0.5 * fit.radius);
    const unflagged = m.extra.map(j => fit.dots[j]).filter(d => !d.flags.length).map(d => `${d.x.toFixed(1)},${d.y.toFixed(1)}`);
    assert.deepEqual(unflagged, []);
    // the dot beside the first, at the truth's 153.6,374.8, settles on it
    const t = truth.findIndex(d => Math.hypot(d.x - 153.6, d.y - 374.8) < 0.5);
    const d = m.pairs.find(p => p.truth === t)?.d;
    assert.ok(d < 0.6, `153.6,374.8: matched ${d?.toFixed(2)} px off`);
});

// Opaque red dots r 9, one mostly under a masked strip (as a box plot's line) beside two others overlapping it: a
// fit input at the radius less `shrink` px, and the truth
const UNDER = { x: 100.3, y: 70.6 }; // px, the dot under the strip
function underStrip(shrink = 0) {
    const r = 9;
    const truth = [{ x: 20, y: 20 }, { x: 50, y: 22 }, { x: 80, y: 19 }, { x: 140, y: 21 }, { x: 170, y: 20 }, { x: 30, y: 140 }, { x: 165, y: 141 },
        UNDER, { x: UNDER.x + 1.8 * r, y: 72 }, { x: UNDER.x + 1.2 * r, y: 72 + 1.6 * r }];
    const width = 200;
    const height = 160;
    const { image } = synthGraph({ width, height, background: [255, 255, 255], blur: 0.7, families: [{ color: [230, 20, 20], alpha: 1, radius: r, points: truth }] });
    const est = estimateFamilies(image).estimates[0];
    const mask = buildMask(image, est).mask.slice();
    // the strip leaves 0.25 of the dot's disc seen, over MIN_VISIBLE_OPAQUE (0.15)
    for (let y = 0; y < height; y++) {
        for (let x = 80; x < UNDER.x + 0.6 * r; x++)
            mask[y * width + x] = 1;
    }
    return { input: fitInput(est.image, est, mask, { ...est.style, radius: r - shrink }), truth };
}
const isUnder = d => Math.hypot(d.x - UNDER.x, d.y - UNDER.y) < 3;

test('regression: rounds that undo their own moves end when one leaves the dots the last did', () => {
    // the dot under the strip is born where 0.17 of it shows, refined to 0.14 and removed as too hidden; before, again
    // in every round to MAX_ROUNDS (6); the birth after the radius refit, with no deaths after it, places it
    const { input, truth } = underStrip();
    const res = fitDots(input);
    const rounds = res.log.filter(l => l.stage === 'round');
    assert.ok(rounds.length <= 2, `${rounds.length} rounds: born/died ${rounds.map(l => `${l.born}/${l.died}`).join(' ')}`);
    assert.ok(res.log.some(l => l.stage === 'repeated'));
    assert.equal(res.dots.length, truth.length);
    assert.equal(matchDots(truth, res.dots, 3).pairs.length, truth.length);
});

test('regression: a fit again at a larger radius starts from the dots the last one found too, not only the Hough candidates', () => {
    // radius 1 px small: the first fit doubles the dots, the second is 0.5 px larger. Before, its candidates were
    // Hough's alone, without the dot under the strip, which births then found again
    const candidates = [];
    const res = fitDots(underStrip(1).input, {}, p => {
        if (p.stage === 'candidates')
            candidates.push(p.dots.some(isUnder));
    });
    assert.ok(res.log.some(l => l.stage === 'doubled'), 'fitted again');
    assert.deepEqual(candidates.slice(0, 2), [false, true]);
    assert.ok(res.dots.some(isUnder));
});
