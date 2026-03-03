# Label Studio Frontend — Findings for This Project

## Interactive annotation trigger

- The ML backend's `predict()` is called via the **interactive-annotating** endpoint when the user finishes drawing a region.
- This is fired by the `regionFinishedDrawing` event in Label Studio Frontend (LSF).
- **The trigger only fires if a label class is selected at the moment the box is drawn.** If the user draws without a class selected, no ML call is made.
- After each accepted prediction, the user must **re-select the label class** (or switch away and back) before the next draw will fire a new prediction. This is a hardcoded LSF limitation — not configurable from the ML backend or label config.

## Auto-Annotation toggle

- The user must enable the **Auto-Annotation** toggle (lightning bolt icon in the toolbar) for interactive calls to fire.
- This toggle is per-session and resets when the page reloads.
- There is no way to force it on by default from the ML backend or label config (community edition).

## XML label config — what works for `VideoRectangle`

```xml
<Video name="video" value="$video" framerate="5.0"/>
<VideoRectangle name="box" toName="video" smart="true"/>
```

- `framerate` on `<Video>` is the only relevant attribute. It controls the timestamp computation in the output sequence. **Must match the actual video FPS or the desired sampling rate.**
- `smart="true"` on `<VideoRectangle>` **has no effect** — `smart`/`smartOnly` are only supported on image tags (`Rectangle`, `Brush`, `Ellipse`, `KeyPoint`, `Polygon`). The interactive flow works solely through the Auto-Annotation toggle.
- There are no XML attributes on `<VideoRectangle>` that control propagation, frame count, or model parameters.

## Passing parameters to the ML backend without restart

Two options, both work in community edition:

1. **`extra_params`**: `Settings → Machine Learning → (edit model) → Extra params`. Set a JSON object, e.g. `{"max_frames": 30}`. Read in `predict()` via `self.extra_params`. Takes effect immediately on save.
2. **`<Number>` tag in label config**: Add a `<Number>` control to the config; read the user-entered value from the current annotation draft via the Label Studio API before running inference.

## What is NOT available in community edition

- `<VideoRectangle>` has no `smart`, `smartOnly`, or propagation XML attributes.
- `ModelResponse` fields cannot affect the labeling UI — no sliders, buttons, or config widgets can be returned from the backend.
- `CustomButton` (LSF) is an Enterprise / embedding-API feature only.
- The ML backend cannot push state updates to the frontend; webhooks are one-directional (LS → ML backend).

## Context structure sent to `predict()`

`context["result"]` is a **list with one entry per LS annotation object** (not just the one just drawn). Each entry:

```python
{
  "id": "Pp6Enh-0Vf",          # LS string object id — stable across calls
  "value": {
    "sequence": [...],          # all keyframes for this object (accumulated)
    "framesCount": 150,
    "duration": 30.0
  }
}
```

- When the user draws a second object, the context contains **both** objects' full accumulated sequences.
- The **last entry** (`context["result"][-1]`) is always the object that was just drawn / most recently interacted with.
- `sequence` entries have: `frame` (1-indexed), `x`, `y`, `width`, `height` (all in percent 0–100), `enabled`, `rotation`, `time`.
