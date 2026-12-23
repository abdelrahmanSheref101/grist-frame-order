import sharp from 'sharp';
import { readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { createRequire } from 'node:module';

// @techstark/opencv-js is a UMD Emscripten build. Awaiting its module object
// hangs (it is thenable but never settles); the reliable pattern is a
// synchronous require followed by onRuntimeInitialized, assigned before any
// await yields to the runtime's async initialization.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const cv: any = createRequire(import.meta.url)('@techstark/opencv-js');
await new Promise<void>((resolve) => {
  cv.onRuntimeInitialized = resolve;
});

interface FrameFeatures {
  name: string;
  thumb: Float32Array; // SxS grayscale, values 0..1
  edge: Float32Array; // SxS Sobel magnitude, clamped 0..1
  hist: Float32Array; // HSV histogram (12x8x8 = 768), sums to 1
  orbPoints: { x: number; y: number }[];
  orbDesc: Uint8Array; // rows of descCols bytes, one row per point
  descCols: number;
  orbDiag: number; // diagonal of the ORB working image, for normalizing displacement
}

const W_THUMB = 0.45;
const W_ORB = 0.4;
const W_EDGE = 0.1;
const W_HIST = 0.05;
const ORB_MATCH_MAX_DIST = 50; // Hamming distance threshold for a "good" ORB match (of 256 bits)
const ORB_CANDIDATE_K = 12; // per-frame shortlist size when N is large
const ORB_ALL_PAIRS_MAX_N = 250; // at or below this, ORB-score every pair

function meanAbsDiff(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}

function median(nums: number[]): number {
  if (!nums.length) return 1;
  const s = [...nums].sort((x, y) => x - y);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

async function extract(path: string, thumbSize: number): Promise<Omit<FrameFeatures, 'name'>> {
  // 1) Luminance thumbnail (sharp): resize + grayscale + raw pixels.
  const thumbOut = await sharp(path)
    .resize(thumbSize, thumbSize, { fit: 'fill' })
    .grayscale()
    .toColourspace('b-w') // force a single channel
    .raw()
    .toBuffer({ resolveWithObject: true });
  const thumbBytes = new Uint8Array(thumbOut.data);
  const thumb = Float32Array.from(thumbBytes, (v) => v / 255);

  // 2) Edge map (OpenCV.js): Sobel gradients on the thumbnail.
  const thumbMat = cv.matFromArray(thumbSize, thumbSize, cv.CV_8UC1, thumbBytes);
  const dx = new cv.Mat();
  const dy = new cv.Mat();
  try {
    cv.Sobel(thumbMat, dx, cv.CV_32F, 1, 0, 3);
    cv.Sobel(thumbMat, dy, cv.CV_32F, 0, 1, 3);
    const edge = new Float32Array(thumbSize * thumbSize);
    for (let i = 0; i < edge.length; i++) {
      const m = Math.hypot(dx.data32F[i], dy.data32F[i]) / 1020; // Sobel kernel scale
      edge[i] = Math.min(1, m);
    }
    var edgeDone = edge;
  } finally {
    thumbMat.delete();
    dx.delete();
    dy.delete();
  }

  // 3) Color histogram (OpenCV.js): HSV bins 12x8x8, L1-normalized.
  const rgbOut = await sharp(path)
    .resize(thumbSize, thumbSize, { fit: 'fill' })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  const rgbMat = cv.matFromArray(thumbSize, thumbSize, cv.CV_8UC3, new Uint8Array(rgbOut.data));
  const hsvMat = new cv.Mat();
  const srcVec = new cv.MatVector();
  const histMat = new cv.Mat();
  const mask = new cv.Mat();
  try {
    cv.cvtColor(rgbMat, hsvMat, cv.COLOR_RGB2HSV);
    srcVec.push_back(hsvMat);
    cv.calcHist(srcVec, [0, 1, 2], mask, histMat, [12, 8, 8], [0, 180, 0, 256, 0, 256]);
    cv.normalize(histMat, histMat, 1, 0, cv.NORM_L1);
    var histDone = Float32Array.from(histMat.data32F);
  } finally {
    rgbMat.delete();
    hsvMat.delete();
    srcVec.delete();
    histMat.delete();
    mask.delete();
  }

  // 4) ORB keypoints (OpenCV.js): grayscale image capped at 640px on the long side.
  const grayOut = await sharp(path)
    .resize({ width: 640, height: 640, fit: 'inside', withoutEnlargement: true })
    .grayscale()
    .toColourspace('b-w')
    .raw()
    .toBuffer({ resolveWithObject: true });
  const { width: w, height: h } = grayOut.info;
  const grayMat = cv.matFromArray(h, w, cv.CV_8UC1, new Uint8Array(grayOut.data));
  const orbMask = new cv.Mat();
  const kp = new cv.KeyPointVector();
  const desc = new cv.Mat();
  // The pinned TechStark build exposes `new cv.ORB(...)`; upstream-style
  // `cv.ORB.create(...)` is kept as a fallback.
  const orb = typeof cv.ORB === 'function' ? new cv.ORB(500) : cv.ORB.create(500);
  try {
    orb.detectAndCompute(grayMat, orbMask, kp, desc);
    const orbPoints: { x: number; y: number }[] = [];
    for (let i = 0; i < kp.size(); i++) {
      const p = kp.get(i).pt;
      orbPoints.push({ x: p.x, y: p.y });
    }
    const descCols = desc.cols || 32;
    const orbDesc = desc.data ? Uint8Array.from(desc.data) : new Uint8Array(0);
    var orbDone = { orbPoints, orbDesc, descCols, orbDiag: Math.hypot(w, h) };
  } finally {
    grayMat.delete();
    orbMask.delete();
    kp.delete();
    desc.delete();
    orb.delete?.();
  }

  return { thumb, edge: edgeDone, hist: histDone, ...orbDone };
}

/**
 * ORB-based distance in [0,1]: 0 = many good matches with tiny displacement
 * (likely adjacent), 1 = no usable matches (likely far apart).
 */
function orbDistance(a: FrameFeatures, b: FrameFeatures): number {
  if (!a.orbPoints.length || !b.orbPoints.length || !a.orbDesc.length || !b.orbDesc.length) return 1;
  const rowsA = Math.floor(a.orbDesc.length / a.descCols);
  const rowsB = Math.floor(b.orbDesc.length / b.descCols);
  if (!rowsA || !rowsB) return 1;

  const matA = cv.matFromArray(rowsA, a.descCols, cv.CV_8UC1, a.orbDesc);
  const matB = cv.matFromArray(rowsB, b.descCols, cv.CV_8UC1, b.orbDesc);
  const matcher = new cv.BFMatcher(cv.NORM_HAMMING, true); // mutual best matches only
  const matches = new cv.DMatchVector();
  try {
    matcher.match(matA, matB, matches);
    const displacements: number[] = [];
    let good = 0;
    for (let i = 0; i < matches.size(); i++) {
      const m = matches.get(i);
      if (m.distance > ORB_MATCH_MAX_DIST) continue;
      const pa = a.orbPoints[m.queryIdx];
      const pb = b.orbPoints[m.trainIdx];
      if (!pa || !pb) continue;
      good++;
      displacements.push(Math.hypot(pa.x - pb.x, pa.y - pb.y) / a.orbDiag);
    }
    const matchRatio = Math.min(
      1,
      good / Math.max(1, Math.min(a.orbPoints.length, b.orbPoints.length)),
    );
    return (1 - matchRatio) * 0.7 + Math.min(1, median(displacements)) * 0.3;
  } finally {
    matA.delete();
    matB.delete();
    matcher.delete();
    matches.delete();
  }
}

/** Raw per-cue distances: [thumb, edge, hist], each nominally in [0,1]. */
function componentDistances(a: FrameFeatures, b: FrameFeatures): [number, number, number] {
  const dThumb = meanAbsDiff(a.thumb, b.thumb);
  const dEdge = meanAbsDiff(a.edge, b.edge);
  const dHist = meanAbsDiff(a.hist, b.hist) / 2; // L1 of two sum-to-1 histograms, halved -> [0,1]
  return [dThumb, dEdge, dHist];
}

/**
 * Robust per-cue scale: median of the upper-triangular values.
 * Raw cue distances occupy very different observed ranges (e.g. thumbnail
 * distances ~0.01 when backgrounds are identical), so dividing by the
 * observed median makes cues comparable before weighted fusion while
 * preserving outlier ratios (true neighbors are extreme low outliers).
 */
function medianScale(values: number[], floor: number): number {
  if (!values.length) return 1;
  const s = [...values].sort((x, y) => x - y);
  const m = s[Math.floor(s.length / 2)];
  // The floor prevents a near-constant cue (median ~ 0, e.g. histograms of a
  // flat synthetic scene) from having its noise amplified to O(1).
  return Math.max(m, floor);
}

/**
 * Simple salesman: greedy nearest-neighbor chain starting from a likely
 * endpoint (the frame whose nearest neighbor is farthest away — an endpoint
 * has only one true neighbor), then 2-opt segment-reversal improvement.
 * Direction (forward vs reversed) is NOT resolved by symmetric distances;
 * see NOTES.md.
 */
function salesmanPath(D: Float32Array, n: number): number[] {
  if (n === 0) return [];
  const at = (i: number, j: number) => D[i * n + j];

  // Likely endpoint: largest nearest-neighbor distance.
  let start = 0;
  let startScore = -1;
  for (let i = 0; i < n; i++) {
    let nearest = Infinity;
    for (let j = 0; j < n; j++) {
      if (j !== i) nearest = Math.min(nearest, at(i, j));
    }
    if (nearest > startScore) {
      startScore = nearest;
      start = i;
    }
  }

  // Greedy nearest-neighbor chain.
  const used = new Array<boolean>(n).fill(false);
  const order: number[] = [start];
  used[start] = true;
  let cur = start;
  while (order.length < n) {
    let best = -1;
    let bestD = Infinity;
    for (let j = 0; j < n; j++) {
      if (!used[j] && at(cur, j) < bestD) {
        bestD = at(cur, j);
        best = j;
      }
    }
    order.push(best);
    used[best] = true;
    cur = best;
  }

  // 2-opt: reverse a segment if it reduces total path cost.
  // Internal edges keep the same symmetric cost, so only boundary edges matter.
  let improved = true;
  let passes = 0;
  while (improved && passes < 10) {
    improved = false;
    passes++;
    for (let i = 0; i < n - 1; i++) {
      for (let j = i + 1; j < n; j++) {
        const before =
          (i > 0 ? at(order[i - 1], order[i]) : 0) + (j < n - 1 ? at(order[j], order[j + 1]) : 0);
        const after =
          (i > 0 ? at(order[i - 1], order[j]) : 0) + (j < n - 1 ? at(order[i], order[j + 1]) : 0);
        if (after + 1e-12 < before) {
          let lo = i;
          let hi = j;
          while (lo < hi) {
            [order[lo], order[hi]] = [order[hi], order[lo]];
            lo++;
            hi--;
          }
          improved = true;
        }
      }
    }
  }
  return order;
}

async function main(): Promise<void> {
  const dir = process.argv[2] ?? '/frames';
  const names = (await readdir(dir))
    .filter((name) => name.toLowerCase().endsWith('.png'))
    .sort();
  const n = names.length;
  if (n === 0) return;
  if (n === 1) {
    console.log(names[0]);
    return;
  }

  // Smaller thumbnails keep the O(N^2) global pass affordable on long videos.
  const thumbSize = n > 800 ? 32 : n > 300 ? 48 : 64;

  const frames: FrameFeatures[] = [];
  for (const name of names) {
    const f = await extract(join(dir, name), thumbSize);
    frames.push({ name, ...f });
  }

  // Pass 1: cheap global component distances for every pair (symmetric matrices).
  const DT = new Float32Array(n * n);
  const DE = new Float32Array(n * n);
  const DH = new Float32Array(n * n);
  const thumbVals: number[] = [];
  const edgeVals: number[] = [];
  const histVals: number[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const [t, e, h] = componentDistances(frames[i], frames[j]);
      DT[i * n + j] = DT[j * n + i] = t;
      DE[i * n + j] = DE[j * n + i] = e;
      DH[i * n + j] = DH[j * n + i] = h;
      thumbVals.push(t);
      edgeVals.push(e);
      histVals.push(h);
    }
  }
  const sT = medianScale(thumbVals, 0.002);
  const sE = medianScale(edgeVals, 0.002);
  const sH = medianScale(histVals, 0.001);
  const globalScaled = (i: number, j: number) =>
    (W_THUMB * (DT[i * n + j] / sT) +
      W_EDGE * (DE[i * n + j] / sE) +
      W_HIST * (DH[i * n + j] / sH)) /
    (W_THUMB + W_EDGE + W_HIST);

  // Preliminary fused matrix (global cues only, robustly scaled).
  const D = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = globalScaled(i, j);
      D[i * n + j] = d;
      D[j * n + i] = d;
    }
  }

  // Pass 2: ORB scoring. Every pair for small N; otherwise only each frame's
  // K nearest global candidates (ORB matching is the expensive part).
  const candidatePairs = new Set<number>();
  if (n <= ORB_ALL_PAIRS_MAX_N) {
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) candidatePairs.add(i * n + j);
    }
  } else {
    const k = Math.min(n - 1, ORB_CANDIDATE_K);
    for (let i = 0; i < n; i++) {
      const idx = Array.from({ length: n }, (_, j) => j)
        .filter((j) => j !== i)
        .sort((x, y) => D[i * n + x] - D[i * n + y])
        .slice(0, k);
      for (const j of idx) candidatePairs.add(Math.min(i, j) * n + Math.max(i, j));
    }
  }
  const orbRaw = new Map<number, number>();
  for (const key of candidatePairs) {
    const i = Math.floor(key / n);
    const j = key % n;
    orbRaw.set(key, orbDistance(frames[i], frames[j]));
  }
  const sO = medianScale([...orbRaw.values()], 0.05);
  for (const [key, dOrb] of orbRaw) {
    const i = Math.floor(key / n);
    const j = key % n;
    const d =
      W_THUMB * (DT[i * n + j] / sT) +
      W_ORB * (dOrb / sO) +
      W_EDGE * (DE[i * n + j] / sE) +
      W_HIST * (DH[i * n + j] / sH);
    D[i * n + j] = d;
    D[j * n + i] = d;
  }

  const order = salesmanPath(D, n);
  for (const idx of order) console.log(frames[idx].name);
}

await main();
