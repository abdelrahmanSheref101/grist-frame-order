# Notes

## How I understood the task

A video is a directory of PNG frames with random filenames and no audio or
other metadata, so the original order can only be recovered from the image
contents. The program must print every frame's filename exactly once, one
per line, in my best guess of the original order. Scoring is on unseen real
videos, so the solution has to generalize — fitting the tiny digits example
(e.g. recognizing the numbers 1–5) would not transfer. Runtime is
`docker build` once, then `docker run --network none` per video on CPU
only, so anything needed must be baked into the image; no downloads or GPU
at run time.

## Architecture I investigated and settled on

This is a similarity/seriation problem, not image classification. A
classifier answers *what* is in a frame — but every frame of a person
walking is classified "person", which says nothing about their order. The
order is hidden in how frames change into each other, so I settled on:

1. **Extract** a compact fingerprint from each frame.
2. **Compare every pair** and build a symmetric difference matrix
   (adjacent frames should be most similar; note a−b = b−a, so distances
   alone form an undirected chain).
3. **Assemble one salesman-style path** through all frames that visits each
   frame exactly once while minimizing total neighbor distance, preferring
   mutual-neighbor evidence but enforcing a single global chain (each frame
   gets at most one predecessor and one successor).
4. **Print** the resulting filenames.

Direction (which end is the start) is a separate sub-problem from ordering,
because similarity is symmetric. I also evaluated heavier alternatives for
the individual stages — learned embeddings (DINO/CLIP), local feature
matching, optical flow, and spectral (eigenvector) seriation — and kept the
architecture above with classical, CPU-friendly stages.

## AI assistance

The exact implementation and the concrete feature choices (which
fingerprints, distance formulas, weights and thresholds) were produced with
an AI coding assistant (explicitly allowed by the README), working under
the architecture above. I directed the design investigation — classification
vs. similarity, global vs. local features, pairwise-matrix cost, and chain
assembly — and verified the result with the tests below.

## Verification

- `examples/digits/`: the correct adjacency chain 1-2-3-4-5 is recovered,
  but printed reversed (see limitations).
- Synthetic 40-frame smooth-motion video with known ground truth:
  undirected adjacency precision/recall 0.92. (An earlier bug let the ORB
  match ratio exceed 1, producing negative distances and 0.08 adjacency;
  fixed with mutual matching and clamping.)
- Docker contract tested exactly as specified, including
  `docker run --rm --network none`.

## Where it still goes wrong

- **Direction:** the chain can come out reversed and individual segments can
  flip; no arrow-of-time model is implemented. Reversible motion
  (pendulums, walking cycles, opening/closing) is ambiguous in principle.
- **Static or near-identical frames** (locked-off camera, pauses) have
  ~zero pairwise distances, so any order of the tied block is arbitrary.
- **Flat or repetitive scenes:** few ORB points, or mostly static-background
  matches, weaken the local-feature cue.
- **Fast motion, blur, occlusions, and scene cuts** violate the
  "adjacent = most similar" assumption the pipeline rests on.
- **Scale:** the global pass is O(N²); above a few hundred frames ORB is
  shortlist-only and thumbnails shrink, trading accuracy for time/memory.
