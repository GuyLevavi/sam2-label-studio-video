# Label Studio ML Backend — API & Integration Findings

## How `predict()` is called

- Called on the **`/predict`** endpoint (POST) by Label Studio when the user draws a region with Auto-Annotation enabled.
- `context["result"]` contains the full current annotation state (all objects, all keyframes so far).
- `tasks[0]` contains the task data including the video URL at `task["data"][value]` where `value` comes from `get_first_tag_occurence("VideoRectangle", "Video")`.

## Reading the label config in code

```python
video_tag = self.label_interface.get_object("video")
fps = float(video_tag.get_attr("framerate") or 25.0)
```

Use `self.label_interface.get_object("<name>")` to access any tag by its `name` attribute, then `.get_attr("<attr>")` to read XML attributes.

## Reading extra_params

```python
max_frames = self.extra_params.get("max_frames", 10)
```

`self.extra_params` is a dict populated from `Settings → Machine Learning → Extra params` (JSON). Changes take effect immediately without restart.

## Downloading video files

```python
video_path = self.get_local_path(video_url, task_id=task_id)
```

`get_local_path` handles both remote URLs (downloads and caches) and local storage paths. Always pass `task_id` so the cache key is task-scoped.

## Result format for `VideoRectangle`

Each entry in `result_entries`:

```python
{
    "id": "<ls_object_id>",        # must match the id from context["result"]
    "from_name": from_name,        # from get_first_tag_occurence
    "to_name": to_name,
    "type": "videorectangle",
    "origin": "manual",
    "value": {
        "framesCount": frames_count,
        "duration": duration,
        "sequence": [
            {
                "frame": <int, 1-indexed>,
                "x": <float, percent>,
                "y": <float, percent>,
                "width": <float, percent>,
                "height": <float, percent>,
                "enabled": True,
                "rotation": 0,
                "time": <float, seconds>   # = (frame - 1) / fps
            },
            ...
        ]
    }
}
```

- **`id` must match** the LS object id from context — if it doesn't, LS creates a new duplicate object.
- `frame` is **1-indexed**; SAM2 internal frame indices are 0-indexed (subtract/add 1 when converting).
- `time` should be `frame_index / fps` (where `frame_index` is 0-indexed).
- Return **one entry per object** in `context["result"]`, even for objects you didn't re-run inference on — pass their existing `sequence` through unchanged to avoid LS overwriting them.

## Multi-object pattern

On each call, only propagate the **active** object (last in context), pass others through:

```python
active_ls_id = context["result"][-1]["id"]
# ... run SAM2 only for active_ls_id ...
for ls_id in all_obj_ids:
    if ls_id == active_ls_id:
        sequence = original_sequence + new_frames  # append propagated
    else:
        sequence = original_sequence               # pass through unchanged
```

This prevents keyframe duplication when the user draws a second object (which would otherwise cause the first object's frames to be re-appended).

## `ModelResponse` / `PredictionValue`

```python
from label_studio_ml.response import ModelResponse
from label_studio_sdk.label_interface.objects import PredictionValue

prediction = PredictionValue(result=result_entries)
return ModelResponse(predictions=[prediction])
```

`ModelResponse` only accepts `model_version` and `predictions`. No additional fields affect the UI.
