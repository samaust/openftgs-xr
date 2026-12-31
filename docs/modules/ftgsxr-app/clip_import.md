# Importing frames in `ftgsxr-app`

How `ftgsxr_app::clip_import` turns folders of PLY frames into a skinned clip (§1.7 Importing frames): what each pass over the frames does and keeps, how primitives are merged, how bones and weights are fitted, and how to read the report. The spec items are F-39, §1.7, §1.15's E-IMPORT-FRAMES, D-61, D-63, D-65 and U-46; this doc explains them and never overrides them. The provisional decisions it relies on are Q-480 to Q-484 in `docs/prd/questions.md`; the clip's reader and writer are `ftgsxr-core/loader.md`'s.

## The parts

| File | What it does |
| --- | --- |
| `mod.rs` | `import_frames` and its public types; the passes, the clip's assembly, the errors |
| `frames.rs` | the files of a folder and their order, one frame's read, the check that every frame holds the same primitives |
| `merge.rs`, `neighbours.rs` | the merge down to a count; the k-d tree that finds neighbours |
| `bones.rs` | the bones of a sample, then every primitive's bones and weights |
| `math.rs` | the seeded generator, eigenvectors, the rotation of a rigid fit, the parallel map |

`import_frames` is a library function; the binary parses the command line and prints the report (`crates/ftgsxr-desktop/src/import.rs`). The one line the library prints itself is the warning that color above degree 0 is dropped.

## The passes over the frames

A long import doesn't fit in memory as frames, so a frame is read, used and dropped, and an object's folder is read three times:

1. **Checks and sample.** The rest frame, the middle one, gives the rest values. The merge is decided on it alone. Every frame is then checked against the first one's count, colors (of degree 0, the ones kept) and opacities, and its size factor taken from its scales against the rest frame's (Q-480); the sampled primitives' positions are kept, with the size factor divided out.
2. **Weights.** After the bones are fitted on the sample, evenly spaced frames are read again. Each adds to a small matrix kept per primitive, so memory doesn't grow with the frames.
3. **Errors.** The clip is written to bytes and read back, and its rows, moved by E19, are compared with every frame. The errors thus include the format's rounding.

The output is written last, through a temporary file, so a failure leaves nothing (Q-484). Every random choice comes from one fixed seed, and the parallel map's results don't depend on the number of threads, so the same frames give the same bytes.

Frames that don't hold the same primitives in the same order fail with E-IMPORT-FRAMES, naming the first frame that differs: without a fixed order there is no motion to fit.

## The merge

With a target count, each object gets its share of it by its primitive count (Q-481). On the rest frame, rounds of pairs join: each primitive looks at its nearest neighbours, a pair costs more the farther apart it is for its size and the more its colors differ, and faint, small ones go first. A merged primitive takes the pair's mean position and color, the covariance of the two together, and an opacity that keeps the opacity times area they had.

`Merge` remembers which merged primitive each row went into and its part in it. That is all the other frames need: a merged primitive's position in any frame is the weighted mean of its members' there, so the merge is decided once and never flickers.

## The bones and the weights

The fit works on a sample of the object's primitives (Q-482).

- **The start.** Primitives that move together and lie together form a cluster: k-means over their positions in several frames, with part of the rest position beside them.
- **The alternation.** Each bone in turn takes, in every frame, the rigid motion that best carries what the other bones leave of its primitives' positions; then the sample's weights are solved again.
- **The weights** of every primitive, not only the sample's, are a least-squares fit over the bones nearest to it, none negative, summing to one, cut to as many as a row stores and solved again for those.

The bones have no parents and form no skeleton, and nothing is read about one: the frames alone decide.

An object with fewer primitives than bones gets one bone per primitive.

## Reading the report

One line per object: its primitives, the frames, and the median, the 99th percentile and the largest error, each as a share of the object's height (Q-483). The error is a distance between positions, so it says nothing of colors, which the import keeps, or of how a merge changes the picture.

A 99th percentile above the figure §1.7 names prints a warning and the clip is still written. What helps, in order: more bones for that object; separate objects for things that move apart, such as a thrown ball. A large maximum with a small 99th percentile is a few primitives between two parts, and rarely shows.
