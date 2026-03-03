# SAM2 Integration — Findings and Bug History

## Setup (SAM2.1 via pip — recommended)

```bash
pip install git+https://github.com/facebookresearch/sam2.git
```

Checkpoints go in `./checkpoints/`. Config paths are relative to the `sam2` package's own `configs/` directory (no repo clone needed). Set `SEGMENT_ANYTHING_2_REPO_PATH=''`.

## Key SAM2 video predictor calls

```python
from sam2.build_sam import build_sam2_video_predictor

predictor = build_sam2_video_predictor(MODEL_CONFIG, checkpoint_path)
inference_state = predictor.init_state(video_path=frame_dir)  # dir of %05d.jpg frames
predictor.reset_state(inference_state)

predictor.add_new_points(
    inference_state=inference_state,
    frame_idx=<int, 0-indexed relative to frame dir>,
    obj_id=<int>,          # must be a Python int, not a string
    points=<np.float32 array shape (N,2), pixel coords>,
    labels=<np.int32 array shape (N,), 1=foreground>,
)

for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
    inference_state=inference_state,
    start_frame_idx=<int>,
    max_frame_num_to_track=<int>,
):
    mask = (out_mask_logits[i] > 0.0).cpu().numpy()
```

- `frame_idx` and `start_frame_idx` are **relative to the frame directory** (0 = first extracted frame).
- `obj_id` must be an integer. Map LS string ids to contiguous ints before passing.
- `out_mask_logits` shape: `(num_objects, 1, H, W)`. Threshold at `> 0.0` for binary mask.

## Frame extraction

SAM2 `init_state` expects a directory of JPEG frames named `%05d.jpg` (00000.jpg, 00001.jpg, ...) — **always starting from 00000.jpg**. Extract only the window you need:

```python
# Extract frames [start_frame, end_frame) from the video, saved as 00000.jpg, 00001.jpg, ...
# All SAM2 frame indices are then relative to start_frame.
```

Convert between absolute video frame index and SAM2 relative index:
```python
relative = absolute - first_frame_idx
absolute = relative + first_frame_idx
```

## BFloat16 / Float32 dtype mismatch — root cause and fix

**Symptom:** `RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float` in `memory_attention.py` → `v_proj`.

**Root cause:** `sam2_video_predictor.py` line 781 explicitly casts stored memory features to BFloat16:
```python
maskmem_features = maskmem_features.to(torch.bfloat16)
```
If the backbone subsequently runs without an active autocast context (e.g. because a module-level `torch.autocast().__enter__()` does not reliably persist across Flask request handling), backbone outputs are Float32 while memory bank entries are BFloat16.

**Fix:** Wrap every `add_new_points` + `propagate_in_video` call in an explicit `torch.autocast` context manager:

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
    predictor.reset_state(inference_state)
    predictor.add_new_points(...)
    for ... in predictor.propagate_in_video(...):
        ...
```

Do **not** rely on `torch.autocast().__enter__()` at module load time — it does not reliably stay active across multiple request invocations in a Flask server.

## `reset_state` clears memory bank but not cached image features

`predictor.reset_state(inference_state)` clears:
- `output_dict_per_obj` (memory bank — BFloat16 maskmem_features live here)
- `point_inputs_per_obj`, `mask_inputs_per_obj`
- `frames_tracked_per_obj`
- All object id mappings

It does **not** clear `cached_features` (single-frame image feature cache). This is fine — cached features are dtype-neutral and only hold the most recent frame anyway.

## Point prompt scaling

`add_new_points` expects **pixel coordinates**, not normalized [0,1]. Scale from LS percent coords:

```python
# LS gives x/y/width/height as percent (0–100); normalize to [0,1] first
x_norm = obj["x"] / 100
# ... build kps array in [0,1] space ...
points_pixels = points_normalized * np.array([frame_width, frame_height])
```

**Do not mutate the normalized array in-place** (`*= width` modifies the original). Use a separate scaled copy so you can safely re-register the same prompts across multiple `reset_state` calls:

```python
scaled_points = {i: prompt["points"] * np.array([width, height]) for i, prompt in enumerate(prompts)}
```

## Multi-object propagation — per-object independent windows

When tracking multiple objects prompted at different frames, propagate each object independently starting from **its own prompt frame**. A single `propagate_in_video` starting at `max(all_prompt_frames)` causes:
- Objects whose prompt is before `start_frame_idx` to miss frames (hole)
- Objects whose prompt equals `start_frame_idx` to get those frames duplicated in subsequent calls

Pattern:
```python
for ls_id in all_obj_ids:
    start_relative = obj_prompt_frame[ls_id] - first_frame_idx
    with torch.autocast(...):
        predictor.reset_state(inference_state)
        _register_all_prompts()  # re-register ALL objects' prompts each time
        for ... in predictor.propagate_in_video(start_frame_idx=start_relative, ...):
            # collect only this object's masks
```

Re-registering all prompts before each pass gives SAM2 cross-object context even though we only collect one object's output per pass.

> **Note:** With the current "only propagate active object" approach (see `label-studio-backend.md`), the per-object loop is only entered once per call. The reset+re-register pattern remains correct and is kept for correctness in case the loop is ever extended.

## Mask → bounding box conversion

```python
mask = mask.squeeze()
y_indices, x_indices = np.where(mask == 1)
if len(x_indices) == 0:
    return None  # object not visible in this frame
xmin, xmax = np.min(x_indices), np.max(x_indices)
ymin, ymax = np.min(y_indices), np.max(y_indices)
h, w = mask.shape
# return as LS percent coords
x_pct = (xmin / w) * 100
y_pct = (ymin / h) * 100
width_pct = ((xmax - xmin + 1) / w) * 100
height_pct = ((ymax - ymin + 1) / h) * 100
```

## Inference state caching

`init_state` is expensive (loads all frames into memory). Cache it keyed by the frame directory path:

```python
_predictor_state_key = ""
_inference_state = None

def get_inference_state(video_dir):
    global _predictor_state_key, _inference_state
    if _predictor_state_key != video_dir:
        _predictor_state_key = video_dir
        _inference_state = predictor.init_state(video_path=video_dir)
    return _inference_state
```

Since `tempfile.TemporaryDirectory()` gives a new path each call, the cache always misses. This is intentional — a persistent frame dir would be needed for cross-call caching, which adds complexity. Current approach: extract + init on every call, keep `MAX_FRAMES_TO_TRACK` small.
