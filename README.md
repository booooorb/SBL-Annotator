# SBL Annotator

SBL Annotator is an independent, cross-platform desktop tool for labeling exact
behavior durations on full videos and exporting an SBL-compatible clip dataset.
It is not an official Single Behavior Lab or ALMIR component.

The editor stores every behavior as a half-open source-frame interval
`[start_frame, end_frame_exclusive)`. You label a bout once; export creates the
overlapping positive, transition, normal, and reviewed hard-negative clips.
Every exported frame label is recomputed from the source interval, so mixed clips
remain mixed instead of inheriting one fabricated clip-wide label.

![Approved interface concept](docs/approved-ui-concept.png)

## Install and run from source

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate       # macOS
# .venv\Scripts\activate        # Windows PowerShell
python -m pip install -e ".[dev]"
sbl-annotator
```

## Labeling workflow

1. Create or open a project, then add one or more constant-frame-rate videos.
2. Choose a behavior class such as `Slip`.
3. Move to its first behavior frame and press `S`.
4. Move to its last behavior frame and press `E`. The UI includes the displayed
   frame and stores its end internally as exclusive.
5. Drag either white bout handle to correct a boundary. Adjacent bouts are valid;
   overlapping mutually exclusive behaviors are rejected.
6. Save the `.sbla.json` project and choose **Export dataset**.

### Merge complete SBL projects

Choose **Merge SBL projects…**, then select two exported SBL project folders and
a new destination. The preflight reads both `config.yaml` files, class lists,
annotation schemas, every referenced clip, physical clip FPS, and physical frame
count. It refuses the merge if any dataset/training setting differs.

The new project contains namespaced clip paths, one combined
`annotations.json`, copied optional raw videos, and a merge audit. Exact duplicate
clip files with identical labels are stored once. Identical clip bytes with
conflicting labels stop the merge. Work occurs in a staging directory and replaces
an existing destination only after full validation, so neither source project is
ever modified and no partial output is retained.

Trained model weights are deliberately not merged: they do not describe the new
combined dataset. The output includes an empty `models/behavior_heads` directory;
train a fresh model on the combined project.

Keyboard controls: `Space` play/pause, left/right arrow one source frame, `S`
start, `E` end, and `Delete` or `Backspace` remove the selected bout. Shift +
left/right moves ten frames. Alt + left/right nudges the selected start boundary;
Alt + Shift + left/right nudges its end. Hold Ctrl while scrolling the timeline
to zoom; scroll without Ctrl to scrub one frame. Drag the body of a Slip segment
to move the whole bout without changing its duration. `Ctrl+Z` restores an
accidental adjustment or deletion.

Normal playback and drag-scrubbing use Qt Multimedia's asynchronous video
pipeline, so high-FPS decoding does not block the editor or its Pause button.
When playback stops or a scrub is released, the preview switches to the exact
OpenCV-decoded source frame used by annotation and export. Nearby one-frame
steps are decoded sequentially instead of performing a costly random seek.

Only label exact `Slip` durations. The editor treats every frame outside those
durations as `No slip`, following the successful V3 workflow. Do not draw long
No-slip bouts manually. The export sampler creates the ordinary No-slip clips;
manual or imported hard negatives are only for specific false-positive regions.

## V3 export defaults

- 60 target FPS and 8 frames per clip
- onset and offset transitions at every position 1–7
- three centered positive windows per bout
- normal-to-positive ratio 2.0 and 0.25-second normal safety margin
- 0.10-second hard-negative safety margin and 6-target-frame separation
- deterministic random seed 42

Sampling reproduces SBL's observable OpenCV behavior:

```text
frame_interval = max(1, round(source_fps / target_fps))
sampled source frame = target frame * frame_interval
```

For example, a source reported as 239.76 FPS uses interval 4 at 60 target FPS.
Constant-frame-rate video is the precision path. OpenCV reports average FPS for
variable-frame-rate files, so the editor warns that those videos should first be
converted to constant frame rate.

## Hard-negative review

To manually designate a false-positive No-slip region, press `S` at its first
frame, move to its last frame, and choose **Mark range No-slip hard negative**.

**Import false positives** reads SBL `inference_results.json` and its optional
external `.arrays.npz`. Candidates default to mean Slip probability at least
0.40, at least 1/8 target-positive samples, a 0.10-second exclusion margin around
real slips, six target frames of separation, and at most 18 candidates per video.
Review is mandatory: checked regions receive exact `No slip` frame labels.

## Export layout

```text
config.yaml
data/
  annotations/
    annotations.json
    export_audit.json
    manifest.csv
  clips/<video>/clip_<target-start>_<ordinal>.mp4
  raw_videos/                 # optional copies
models/behavior_heads/        # intentionally empty
```

Exports are built in a staging directory, decoded and validated, then moved into
place. A failed or canceled export never replaces the previous complete dataset.
MP4 bytes can differ between Windows and macOS codec builds, while sampled frames,
timing, schema, and names stay deterministic.

## Headless export

```bash
sbl-annotator-export project.sbla.json --output ./experiment
```

Use `--overwrite` for atomic replacement and `--copy-raw` to copy source videos.

## Development

```bash
pytest
pyinstaller packaging/sbl_annotator.spec --noconfirm
```

Unsigned macOS and Windows packages are built in GitHub Actions. Apple
notarization and Windows code signing require credentials and are intentionally
outside the first version.
