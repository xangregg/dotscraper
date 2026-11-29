// Module worker that runs the scan for dot families off the main thread: on large images it takes up to a minute,
// and on the main thread the browser called the page unresponsive. It only wraps src/core/ functions.
//
// Messages in: { op, ...args }, one at a time (to stop one, the page terminates the worker):
//   'scan'   { image, jpeg, tryNoisy, bounds }: extract.js scanFamilies on the image as decoded. With tryNoisy, the
//            scan is made with exact and with noisy color matching, and the one that finds more families with a
//            radius wins. `bounds` are the plot's sides (axes.js plotBounds): a family beyond them is left out.
//            The result is scanFamilies' without the image as analyzed, which the page makes for itself.
//   'pass'   { image, which, jpeg, bounds }: one pass of that scan (extract.js scanPass), 'first', 'noisy' or 'plain',
//            on the image as decoded (the noisy pass restores its chroma here). The page runs an image's passes at
//            once, each in a worker of its own, and picks among them with scanChoice.
//   'seed'   { image, seed, jpeg, radii }: families.js pickedEstimate of a picked color, beside the families found
//            (their radii, px).
//   'opaque' { image, jobs: [{ seed, opts }] }: opaqueFamilyEstimate for each.
// Out: { type: 'progress', label, fraction } (0–1 of the whole request, or of the pass), then { type: 'result', result } or
// { type: 'error', message }.

import { scanFamilies, scanPass } from './core/extract.js';
import { restoreChroma } from './core/jpeg.js';
import { opaqueFamilyEstimate } from './core/style.js';
import { pickedEstimate } from './core/families.js';

const progress = (label, fraction) => self.postMessage({ type: 'progress', label, fraction });

function scan({ image, jpeg, tryNoisy, bounds }) {
    const { work, ...result } = scanFamilies(image, { jpeg, tryNoisy, bounds, onProgress: progress });
    return result;
}

function pass({ image, which, jpeg, bounds }) {
    return scanPass(which === 'noisy' ? restoreChroma(image) : image, which, { jpeg, bounds, onProgress: progress });
}

function opaque({ image, jobs }) {
    return jobs.map(({ seed, opts }, k) => {
        progress('Measuring the dot families again', k / jobs.length);
        return opaqueFamilyEstimate(image, seed, opts);
    });
}

self.onmessage = e => {
    const { op, ...args } = e.data;
    try {
        let result;
        if (op === 'scan')
            result = scan(args);
        else if (op === 'pass')
            result = pass(args);
        else if (op === 'seed')
            result = pickedEstimate(args.image, args.seed, {
                jpeg: args.jpeg, radii: args.radii, onProgress: f => progress('Measuring the color', f),
            });
        else if (op === 'opaque')
            result = opaque(args);
        else
            throw new Error(`unknown scan op ${op}`);
        self.postMessage({ type: 'result', result });
    }
    catch (err) {
        self.postMessage({ type: 'error', message: err.message });
    }
};
