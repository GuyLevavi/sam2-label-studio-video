<!--
---
title: SAM2 with Videos
type: guide
tier: all
order: 15
hide_menu: true
hide_frontmatter_title: true
meta_title: Using SAM2 with Label Studio for Video Annotation
categories:
    - Computer Vision
    - Video Annotation
    - Object Detection
    - Segment Anything Model
image: "/guide/ml_tutorials/sam2-video.png"
---
-->

# Using SAM2 with Label Studio for Video Annotation

This guide describes how to use **SegmentAnything 2 (SAM2 / SAM2.1)** with Label Studio for interactive video object tracking.

For working with images instead of video, see the [segment_anything_2_image example](https://github.com/HumanSignal/label-studio-ml-backend/tree/master/label_studio_ml/examples/segment_anything_2_image).

![sam2](./Sam2Video.gif)

## How it works

1. The user draws a bounding box on a video frame in the Label Studio UI with **Auto-Annotation** enabled and a label class selected.
2. Label Studio sends the drawn region to the ML backend via the interactive-annotating endpoint.
3. The ML backend runs SAM2 on a window of extracted frames starting at the drawn frame, propagates the mask forward for `MAX_FRAMES_TO_TRACK` frames, converts each mask to a bounding box, and returns the tracked sequence as a prediction.
4. Label Studio merges the returned sequence with the user-drawn keyframe and displays the tracked boxes on the video timeline.

## Before you begin

Install the [Label Studio ML backend](https://github.com/HumanSignal/label-studio-ml-backend?tab=readme-ov-file#quickstart).

## Running from source

### 1. Install the ML backend

```bash
git clone https://github.com/HumanSignal/label-studio-ml-backend.git
cd label-studio-ml-backend
pip install -e .
cd label_studio_ml/examples/segment_anything_2_video
pip install -r requirements.txt
```

### 2. Install SAM2 / SAM2.1

**SAM2.1** (recommended — install via pip, no separate repo clone needed):

```bash
pip install git+https://github.com/facebookresearch/sam2.git
# Download checkpoints into the segment_anything_2_video/checkpoints/ directory:
mkdir -p checkpoints
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
# Other available checkpoints: sam2.1_hiera_small.pt, sam2.1_hiera_base_plus.pt, sam2.1_hiera_large.pt
```

**Original SAM2** (clone the repo alongside the backend):

```bash
cd label_studio_ml/examples/segment_anything_2_video
git clone https://github.com/facebookresearch/segment-anything-2.git
cd segment-anything-2 && pip install -e . && cd ..
# Download checkpoints per the SAM2 official docs into segment-anything-2/checkpoints/
```

### 3. Set environment variables

```bash
export LABEL_STUDIO_URL=http://localhost:8080
export LABEL_STUDIO_API_KEY=<your-api-key>
```

Model-specific variables — choose one set:

```bash
# SAM2.1 tiny (installed as package, no repo clone)
export SEGMENT_ANYTHING_2_REPO_PATH=''
export MODEL_CHECKPOINT=sam2.1_hiera_tiny.pt
export MODEL_CONFIG=configs/sam2.1/sam2.1_hiera_t.yaml

# Original SAM2 large (with repo cloned at segment-anything-2/)
export SEGMENT_ANYTHING_2_REPO_PATH=segment-anything-2
export MODEL_CHECKPOINT=sam2_hiera_large.pt
export MODEL_CONFIG=sam2_hiera_l.yaml
```

### 4. Start the ML backend

Run from the `examples/` directory:

```bash
cd label_studio_ml/examples
label-studio-ml start ./segment_anything_2_video
```

To use a different port: `label-studio-ml start ./segment_anything_2_video -p 9091`

### 5. Connect to Label Studio

Go to `Settings -> Machine Learning -> Add Model`, enter `http://localhost:9090` as the URL, and enable **Interactive preannotations**.

If Label Studio and the ML backend run on different machines, replace `localhost` with the appropriate IP or hostname.

## Labeling config

```xml
<View>
    <Labels name="videoLabels" toName="video" allowEmpty="true">
        <Label value="Person" background="#11A39E"/>
        <Label value="Car" background="#D4380D"/>
    </Labels>

    <!-- Set framerate to match your video or desired sampling rate.
         This value is used to compute timestamps in the output sequence. -->
    <Video name="video" value="$video" framerate="5.0"/>
    <VideoRectangle name="box" toName="video" smart="true"/>
</View>
```

> **Note:** The `smart="true"` attribute on `<VideoRectangle>` is currently documented in some older examples but has no effect — `<VideoRectangle>` does not support the `smart`/`smartOnly` XML attributes (those are for image tags like `<Rectangle>`, `<Brush>`, etc.). The interactive flow works through the **Auto-Annotation** toggle in the UI, not through the `smart` attribute.

## Interactive annotation workflow

1. Open a task in the Label Studio UI.
2. Enable the **Auto-Annotation** toggle (lightning bolt icon in the toolbar).
3. Select a label class (e.g. "Person").
4. Draw a bounding box on the video frame you want to start tracking from.
5. The ML backend runs SAM2 and returns tracked bounding boxes for the next `MAX_FRAMES_TO_TRACK` frames.

### Trigger quirk

The `regionFinishedDrawing` event that fires the interactive call only triggers when a label class is selected *at the moment the box is drawn*. If you have already selected a class and drawn a box previously, you may need to switch to a different class and switch back before drawing again to re-trigger inference. This is a Label Studio frontend limitation that cannot be worked around from the ML backend side.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `DEVICE` | `cuda` | PyTorch device (`cuda` or `cpu`). CPU inference is very slow. |
| `MODEL_CHECKPOINT` | `sam2_hiera_large.pt` | SAM2 checkpoint filename, looked up under the `checkpoints/` directory. |
| `MODEL_CONFIG` | `sam2_hiera_l.yaml` | SAM2 model config path, relative to the `sam2` package configs directory. |
| `SEGMENT_ANYTHING_2_REPO_PATH` | `segment-anything-2` | Path to the SAM2 repo clone, relative to the backend directory. Set to `''` when using the `sam2` package installed directly via pip. |
| `MAX_FRAMES_TO_TRACK` | `10` | Number of frames to propagate forward from the drawn keyframe. |
| `MAX_CONTEXT_PROMPTS_PER_OBJECT` | `1` | Maximum number of prior keyframes per tracked object used as SAM2 prompts in a single call. Keeping this at `1` prevents the frame extraction window from growing unboundedly as the user accumulates keyframes across multiple interactive calls. Increase it to use more historical context at the cost of a larger extraction window per call. |
| `LABEL_STUDIO_URL` | *(required)* | URL of the Label Studio instance. |
| `LABEL_STUDIO_API_KEY` | *(required)* | Label Studio API key (available in your profile settings). |

## Frontend customization — what is and is not possible

Label Studio's community edition does not expose in-UI controls for ML backend parameters. This section documents what was investigated and what the options are.

### What is not available

- **`<VideoRectangle>` has no `smart`, `smartOnly`, or propagation XML attributes.** The `smart`/`smartOnly` attributes in the Label Studio schema are supported only for image-based control tags (`Rectangle`, `Brush`, `Ellipse`, `KeyPoint`, `Polygon`, and their `Labels` variants).
- **`ModelResponse` carries only `model_version` and `predictions`.** There are no response fields that affect the labeling UI (no sliders, buttons, or config fields).
- **`CustomButton` in LSF is an Enterprise/embedding-API feature** and is not accessible from a community ML backend.
- **Webhooks are one-directional** (Label Studio → ML backend). The ML backend cannot push UI state updates back to the frontend.

### Workarounds for dynamic `MAX_FRAMES_TO_TRACK` without restart

- **`extra_params`**: In `Settings -> Machine Learning -> (edit model) -> Extra params`, set a JSON value such as `{"max_frames": 30}`. Read it in `predict()` via `self.extra_params`. This takes effect immediately after saving, without restarting the backend.
- **`<Number>` tag**: Add `<Number name="frames" toName="video" .../>` to the label config. The backend can fetch the current annotation draft via the Label Studio API to read the user-entered value before running inference.

## Memory and stability

- Each interactive call extracts `MAX_FRAMES_TO_TRACK + 1` frames from the video into a temporary directory. At large values (30+) or with high-resolution video, this can exhaust system RAM and cause the backend process to be killed by the OS OOM killer.
- `MAX_CONTEXT_PROMPTS_PER_OBJECT=1` (the default) ensures each call only ever processes one prompt frame's worth of history per object, keeping the extraction window at a fixed size of `MAX_FRAMES_TO_TRACK + 1` frames regardless of how many keyframes the user has accumulated.
- If the backend process is killed unexpectedly, restart it with the same start command.

## Known limitations

- SAM2 requires a GPU. CPU inference is extremely slow and not recommended for video.
- Only one object is tracked per interactive call. Multi-object support requires extending the result construction in `model.py` (the internal SAM2 inference already supports multiple objects).
- No Docker support yet.
- The interactive trigger requires a label class to be selected (and re-selected after each prior draw) — this is a Label Studio frontend limitation.
- Video segmentation (returning masks instead of bounding boxes) is not currently supported.

## Customization

The ML backend logic lives entirely in `model.py`. The main methods to extend are:

- `predict()` — main entry point; handles context extraction, frame splitting, SAM2 inference, and result construction.
- `get_prompts()` — converts Label Studio annotation context into SAM2 point prompts.
- `_get_video_metadata()` — reads FPS from the label config and frame count/duration from context.
- `convert_mask_to_bbox()` — converts a SAM2 output mask to a Label Studio bounding box dict.
