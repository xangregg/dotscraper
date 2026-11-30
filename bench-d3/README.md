# bench-d3: scatterplots and dot plots drawn by d3 on a canvas

Thirty-six figures drawn by d3 (7.9.0) on an HTML canvas for this project, to benchmark the finding of dots on another
renderer's antialiasing and in d3's usual styles: one to six colors, opaque and translucent dots, dots outlined in a
darker shade or in white, rings, small and large markers, legends and text, gridlines, number formats (thousands
separators, decimals, SI suffixes, "e" notation, the minus sign U+2212), log scales, turned labels, and fitted
lines, bands, error bars, box plots, jittered strips and beeswarms, some with box plots drawn over them.
Run with `npm run bench -- --set bench-d3` (the dots, placed through the detected ticks and scored by color group or
by lane) and `npm run bench:labels -- --set bench-d3` (the axes and their labels).

Nothing here comes from a publication: `make.js` draws every figure from seeded random points and writes, beside
each, a CSV of the points in data units (x, y and a group when the dots have colors) with the tick values in header
lines, as `bench-r2/` does. d3's scales place everything and choose the ticks and their labels; d3-axis draws only
SVG, so `make.js` draws the axes in its style (6 px ticks, labels in 10px sans-serif, the domain line with its outer
ticks) or in the style of Bostock's examples and Observable Plot (no domain line, gridlines at 10% opacity).
The committed images are Chrome's on macOS, the text in its sans-serif (Helvetica).

Each CSV's header also gives the scales' min and max and the plot area in px (`tools/truth-csv.mjs`'s convention:
the edge pixels' centers at min and max, so on a 2x canvas the plot area starts on a half pixel), though the
benchmark places these sets through the detected ticks alone. On a category axis the lanes are numbered 1, 2, … in
the header and the x column, as in `bench3/`, the axis showing their names.

The dots stay off the axis lines except in `basic` and `sci`: in the first drawing (2026-11-28) eight figures had a dot
on the y axis line, as d3 draws data whose extent nices to a tick, and in each Dot Scraper found none of the y ticks
past that dot, so their truth couldn't be placed. Those two keep it as the finding (found since 2026-11-29: the axis
line is carried on through dots over it); the others' data now stops short of the axes' ends.

To draw them again, from the repository's root: `npm install` (d3 is a dev dependency, served from `node_modules`),
`npm run serve`, then `node bench-d3/make.mjs`. It opens `make.html` in headless Chrome through
`tools/check-page.mjs`, writes the PNGs and CSVs here, and checks each CSV against its image: the truth placed through
the ticks Dot Scraper detects, as the benchmark places it, against the dots' positions as drawn. It prints the largest
difference in px, or why the detected ticks can't place the truth. `make.html` opened in a browser shows the figures.

| image | dots | scale | what it shows |
|---|---|---|---|
| `basic` | 120 | 1x | d3's default axes, steelblue dots, r 3.5, one dot on the y axis line |
| `hollow` | 150 | 1x | Bostock's scatterplot: rings 1.5 px wide, gridlines, no domain line, axis titles with arrows |
| `alpha-light` | 250 | 2x | one color at alpha 0.6 |
| `alpha-heavy` | 800 | 1x | one color at alpha 0.25, two overlapping clusters |
| `dense` | 2500 | 2x | small black dots at alpha 0.15, Plot's style |
| `tiny` | 600 | 1x | opaque dark gray dots, r 1.5 |
| `tiny2` | 600 | 1x | `tiny`'s points with dots of r 2.5 |
| `large` | 60 | 1x | dots r 8 at alpha 0.7, Plot's style |
| `groups3` | 150 | 1x | three colors (category10), a legend inside the plot |
| `groups6` | 240 | 2x | six colors (Tableau10), a legend beside the plot |
| `groups-alpha` | 450 | 1x | three colors (Set1) at alpha 0.5 overlapping each other, a legend |
| `stroke-darker` | 120 | 1x | two colors (Set2) outlined in a darker shade of each |
| `stroke-white` | 220 | 1x | dots r 6 outlined in white, overlapping |
| `fill-alpha-stroke` | 150 | 1x | three colors (Dark2), fill at alpha 0.3 and an opaque outline in the same color |
| `thousands` | 150 | 1x | labels with thousands separators (`10,000`), Plot's style |
| `decimals` | 140 | 1x | labels with fixed decimals (`0.1`, `−0.10`), negative values |
| `si` | 160 | 2x | SI suffixes, one per axis as d3's tick format picks them (`0M`, `0.2M` … `2M`; `−10k` … `50k`) |
| `sci` | 120 | 1x | a y axis in "e" notation (`2e+6`) with its title turned along it, dots on both axis lines |
| `log-x` | 150 | 1x | a log x axis, 1 to 100,000, unlabeled ticks between the powers of ten |
| `log-log` | 200 | 2x | both axes log (`0.01` to `100`, `1` to `1M`), gridlines at every tick |
| `rotated` | 130 | 1x | x labels like `1,200,000` turned 45° |
| `lm-line` | 90 | 1x | a least-squares line over the dots |
| `lm-band-under` | 100 | 2x | a 95% band and line under the dots, all in one color |
| `lm-band-over` | 140 | 1x | two colors, each with its band at alpha 0.15 and line over the dots, a legend |
| `smooth` | 160 | 1x | a kernel smoother and its band over gray dots at alpha 0.5, horizontal gridlines only |
| `error-bars` | 25 | 1x | dots over vertical error bars with caps |
| `annotated` | 70 | 1x | a title, a subtitle, labels beside 8 dots and a dashed y = x line |
| `strip-jitter` | 160 | 1x | four lanes of jittered dots at alpha 0.6 |
| `beeswarm` | 210 | 2x | three lanes in a beeswarm, a color each, no domain lines |
| `box-dots` | 90 | 1x | box plots under jittered dots in three lanes |
| `swarm-box-oscc` | 700 | 2x | after bench-local's beeswarm-boxplot, clean: gray and red swarms of touching dots, r 3, open black box plots over them with a 5 px median and dashed whiskers with solid caps, outliers outlined in black |
| `swarm-box-four` | 330 | 1x | four swarms (category10), r 3.5, box plots over them with a 3 px median and solid whiskers with caps, outliers plain |
| `swarm-box-dashed` | 460 | 2x | three swarms (Tableau10) of small touching dots, r 2.5, heavy 2 px boxes, a 7 px median, dotted whiskers without caps, outliers outlined 1.5 px in black, no domain lines |
| `swarm-box-pair` | 160 | 1x | two swarms of dots r 4 overlapping by 1 px, box plots with a 4 px median and long-dashed whiskers with caps, outliers outlined in black |
| `swarm-box-ringed` | 150 | 1x | three swarms (gray, red, blue) of dots r 7, box plots over them, 7 outliers in 6 px black rings stroked on the dots' edge (the fill shows to 4 px), as R's pch 21 with a heavy line; two of the gray ones touch |
| `quadrants` | 180 | 1x | negative values, dashed lines through zero across the dots |
