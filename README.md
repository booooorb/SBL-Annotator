# SBL Annotator

SBL Annotator is an independent Windows/macOS desktop app for labeling exact
behavior durations on full videos and exporting SBL-compatible datasets. It is
not an official Single Behavior Lab or ALMIR component.

![SBL Annotator application](docs/sbl-annotator-application.png)

## Install and run

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # macOS
# .venv\Scripts\activate          # Windows PowerShell
python -m pip install -e ".[dev]"
sbl-annotator
```

## Label and export

1. Add a constant-frame-rate video.
2. Go to the first `Slip` frame and press `S`.
3. Go to the last `Slip` frame and press `E`.
4. Adjust the bout handles if needed. Leave all normal frames unlabeled—the app
   treats them as `No slip`.
5. Save the `.sbla.json` project and choose **Export dataset…**.

The V3 export profile uses 60 FPS, 8-frame clips, every onset/offset transition
position, three centered Slip windows, a 2:1 No-slip ratio, and random seed 42.
Mixed clips retain exact per-frame labels.

Useful controls: `Space` play/pause, arrows move one frame, `Shift` + arrows move
ten frames, `Delete` removes a bout, and `Ctrl+Z` undoes a change.

## Merge SBL projects

Choose **Merge SBL projects…** to combine two complete exported SBL projects.
The app verifies their classes, configuration, FPS, clip length, and training
settings before combining clips, annotations, raw videos, and audit files.

Both source projects remain unchanged. Model weights are not merged; train a new
model on the combined dataset.

## Development

```bash
pytest
pyinstaller packaging/sbl_annotator.spec --noconfirm
```

GitHub Actions builds unsigned macOS and Windows packages.
