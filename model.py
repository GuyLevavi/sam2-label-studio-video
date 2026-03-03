import torch
import numpy as np
import os
import pathlib
import cv2
import tempfile
import logging

from typing import List, Dict, Optional
from uuid import uuid4
from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse
from label_studio_sdk.label_interface.objects import PredictionValue
from PIL import Image
from sam2.build_sam import build_sam2, build_sam2_video_predictor

logger = logging.getLogger(__name__)


DEVICE = os.getenv("DEVICE", "cuda")
SEGMENT_ANYTHING_2_REPO_PATH = os.getenv(
    "SEGMENT_ANYTHING_2_REPO_PATH", "segment-anything-2"
)
MODEL_CONFIG = os.getenv("MODEL_CONFIG", "sam2_hiera_l.yaml")
MODEL_CHECKPOINT = os.getenv("MODEL_CHECKPOINT", "sam2_hiera_large.pt")
MAX_FRAMES_TO_TRACK = int(os.getenv("MAX_FRAMES_TO_TRACK", 10))
# Maximum number of most-recent sequence frames per object to use as SAM2 prompts.
# Keeping this small (default=1) prevents the extraction window from growing unboundedly
# as tracked frames accumulate across repeated interactive calls.
MAX_CONTEXT_PROMPTS_PER_OBJECT = int(os.getenv("MAX_CONTEXT_PROMPTS_PER_OBJECT", 1))

if DEVICE == "cuda":
    if torch.cuda.get_device_properties(0).major >= 8:
        # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

# Whether to wrap SAM2 inference calls with bfloat16 autocast.
# Using a context manager per-call (instead of __enter__() at module load) ensures
# the autocast is reliably active for every add_new_points / propagate_in_video
# invocation, including the second and subsequent ones within the same request.
_USE_BFLOAT16 = DEVICE == "cuda"


# build path to the model checkpoint
sam2_checkpoint = str(
    pathlib.Path(__file__).parent
    / SEGMENT_ANYTHING_2_REPO_PATH
    / "checkpoints"
    / MODEL_CHECKPOINT
)
predictor = build_sam2_video_predictor(MODEL_CONFIG, sam2_checkpoint)


# manage cache for inference state
# TODO: make it process-safe and implement cache invalidation
_predictor_state_key = ""
_inference_state = None


def get_inference_state(video_dir):
    global _predictor_state_key, _inference_state
    if _predictor_state_key != video_dir:
        _predictor_state_key = video_dir
        _inference_state = predictor.init_state(video_path=video_dir)
    return _inference_state


class NewModel(LabelStudioMLBase):
    """Custom ML Backend model"""

    def split_frames(self, video_path, temp_dir, start_frame=0, end_frame=100):
        # Open the video file
        logger.debug(f"Opening video file: {video_path}")
        video = cv2.VideoCapture(video_path)

        # check if loaded correctly
        if not video.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        else:
            # display number of frames
            logger.debug(
                f"Number of frames: {int(video.get(cv2.CAP_PROP_FRAME_COUNT))}"
            )

        # Seek directly to start_frame to avoid reading (and discarding) every
        # preceding frame, which would cause an effective infinite loop for large
        # start_frame values.
        video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_count = 0
        while True:
            if start_frame + frame_count >= end_frame:
                break

            # Read a frame from the video
            success, frame = video.read()

            # If frame is read correctly, success is True
            if not success:
                logger.error(f"Failed to read frame {start_frame + frame_count}")
                break

            # Generate a filename for the frame using the pattern with frame number: '%05d.jpg'
            frame_filename = os.path.join(temp_dir, f"{frame_count:05d}.jpg")
            if os.path.exists(frame_filename):
                logger.debug(
                    f"Frame {start_frame + frame_count}: {frame_filename} already exists"
                )
                yield frame_filename, frame
            else:
                # Save the frame as an image file
                cv2.imwrite(frame_filename, frame)
                logger.debug(f"Frame {start_frame + frame_count}: {frame_filename}")
                yield frame_filename, frame

            frame_count += 1

        # Release the video object
        video.release()

    def get_prompts(self, context) -> List[Dict]:
        logger.debug(f"Extracting keypoints from context: {context}")
        prompts = []
        if not context or not context.get("result"):
            return []
        for ctx in context["result"]:
            # Process each video tracking object separately
            obj_id = ctx["id"]
            # Use only the last MAX_CONTEXT_PROMPTS_PER_OBJECT frames per object to
            # keep the SAM2 extraction window small as sequences accumulate over time.
            sequence = sorted(ctx["value"]["sequence"], key=lambda s: s["frame"])
            sequence = sequence[-MAX_CONTEXT_PROMPTS_PER_OBJECT:]
            for obj in sequence:
                x = obj["x"] / 100
                y = obj["y"] / 100
                box_width = obj["width"] / 100
                box_height = obj["height"] / 100
                frame_idx = obj["frame"] - 1

                # SAM2 video works with keypoints - convert the rectangle to the set of keypoints within the rectangle

                # bbox (x, y) is top-left corner
                kps = [
                    # center of the bbox
                    [x + box_width / 2, y + box_height / 2],
                    # half of the bbox width to the left
                    [x + box_width / 4, y + box_height / 2],
                    # half of the bbox width to the right
                    [x + 3 * box_width / 4, y + box_height / 2],
                    # half of the bbox height to the top
                    [x + box_width / 2, y + box_height / 4],
                    # half of the bbox height to the bottom
                    [x + box_width / 2, y + 3 * box_height / 4],
                ]

                points = np.array(kps, dtype=np.float32)
                labels = np.array([1] * len(kps), dtype=np.int32)
                prompts.append(
                    {
                        "points": points,
                        "labels": labels,
                        "frame_idx": frame_idx,
                        "obj_id": obj_id,
                    }
                )

        return prompts

    def _get_video_metadata(self, context):
        """Return (frames_count, duration) from context for output metadata,
        and fps from the label config <Video framerate="..."> attribute."""
        frames_count = context["result"][0]["value"]["framesCount"]
        duration = context["result"][0]["value"]["duration"]
        # Read fps from label config so it stays correct when the user changes
        # the <Video framerate="..."> attribute without touching the annotation.
        video_tag = self.label_interface.get_object("video")
        fps = float(video_tag.get_attr("framerate") or 25.0)
        return frames_count, duration, fps

    # def convert_mask_to_bbox(self, mask):
    #     # convert mask to bbox
    #     h, w = mask.shape[-2:]
    #     mask_int = mask.reshape(h, w, 1).astype(np.uint8)
    #     contours, _ = cv2.findContours(mask_int, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #     if len(contours) == 0:
    #         return None
    #     x, y, w, h = cv2.boundingRect(contours[0])
    #     return {
    #         'x': x,
    #         'y': y,
    #         'width': w,
    #         'height': h
    #     }

    def convert_mask_to_bbox(self, mask):
        # squeeze
        mask = mask.squeeze()

        y_indices, x_indices = np.where(mask == 1)
        if len(x_indices) == 0 or len(y_indices) == 0:
            return None

        # Find the min and max indices
        xmin, xmax = np.min(x_indices), np.max(x_indices)
        ymin, ymax = np.min(y_indices), np.max(y_indices)

        # Get mask dimensions
        height, width = mask.shape

        # Calculate bounding box dimensions
        box_width = xmax - xmin + 1
        box_height = ymax - ymin + 1

        # Normalize and scale to percentage
        x_pct = (xmin / width) * 100
        y_pct = (ymin / height) * 100
        width_pct = (box_width / width) * 100
        height_pct = (box_height / height) * 100

        return {
            "x": round(x_pct, 2),
            "y": round(y_pct, 2),
            "width": round(width_pct, 2),
            "height": round(height_pct, 2),
        }

    def dump_image_with_mask(
        self, frame, mask, output_file, obj_id=None, random_color=False
    ):
        from matplotlib import pyplot as plt

        if random_color:
            color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
        else:
            cmap = plt.get_cmap("tab10")
            cmap_idx = 0 if obj_id is None else obj_id
            color = np.array([*cmap(cmap_idx)[:3], 0.6])
        h, w = mask.shape[-2:]
        mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)

        # create an image file to display image overlayed with mask
        mask_image = (mask_image * 255).astype(np.uint8)
        mask_image = cv2.cvtColor(mask_image, cv2.COLOR_BGRA2BGR)
        mask_image = cv2.addWeighted(frame, 1.0, mask_image, 0.8, 0)
        logger.debug(
            f"Shapes: frame={frame.shape}, mask={mask.shape}, mask_image={mask_image.shape}"
        )
        # save in file
        logger.debug(f"Saving image with mask to {output_file}")
        cv2.imwrite(output_file, mask_image)

    def predict(
        self, tasks: List[Dict], context: Optional[Dict] = None, **kwargs
    ) -> ModelResponse:
        """Returns the predicted mask for a smart keypoint that has been placed."""

        if not context or not context.get("result"):
            return ModelResponse(predictions=[])
        from_name, to_name, value = self.get_first_tag_occurence(
            "VideoRectangle", "Video"
        )

        task = tasks[0]
        task_id = task["id"]
        # Get the video URL from the task
        video_url = task["data"][value]

        # cache the video locally
        video_path = self.get_local_path(video_url, task_id=task_id)
        logger.debug(f"Video path: {video_path}")

        # get prompts from context
        prompts = self.get_prompts(context)
        if not prompts:
            return ModelResponse(predictions=[])

        # Only propagate the object that was just drawn (the last one in context).
        # All other objects already have their sequences from a previous call; we
        # pass those through unchanged to avoid duplicating their keyframes.
        active_ls_id = context["result"][-1]["id"]
        active_prompts = [p for p in prompts if p["obj_id"] == active_ls_id]
        if not active_prompts:
            return ModelResponse(predictions=[])

        all_obj_ids = list(
            dict.fromkeys(p["obj_id"] for p in prompts)
        )  # ordered, deduped
        # SAM2 requires integer object IDs; map LS string ids → contiguous ints
        obj_ids = {obj_id: i for i, obj_id in enumerate(all_obj_ids)}

        # Per-object prompt frame (the keyframe SAM2 will start from for that object)
        obj_prompt_frame = {p["obj_id"]: p["frame_idx"] for p in prompts}

        first_frame_idx = min(p["frame_idx"] for p in active_prompts)
        last_frame_idx = max(p["frame_idx"] for p in active_prompts)
        frames_count, duration, fps = self._get_video_metadata(context)

        frames_to_track = MAX_FRAMES_TO_TRACK

        logger.debug(
            f"Number of prompts: {len(prompts)}, "
            f"first_frame_idx: {first_frame_idx}, "
            f"last_frame_idx: {last_frame_idx}, "
            f"obj_prompt_frame: {obj_prompt_frame}"
        )

        # Split the video into frames — window covers all prompt frames + tracking horizon
        with tempfile.TemporaryDirectory() as temp_dir:
            frames = list(
                self.split_frames(
                    video_path,
                    temp_dir,
                    start_frame=first_frame_idx,
                    end_frame=last_frame_idx + frames_to_track + 1,
                )
            )
            height, width, _ = frames[0][1].shape
            logger.debug(f"Video width={width}, height={height}")

            inference_state = get_inference_state(temp_dir)
            predictor.reset_state(inference_state)

            # Pre-compute pixel-scaled points for each active prompt once.
            scaled_points = {
                i: prompt["points"] * np.array([width, height], dtype=np.float32)
                for i, prompt in enumerate(active_prompts)
            }

            def _register_all_prompts():
                """Add every active prompt to the current inference_state."""
                for i, prompt in enumerate(active_prompts):
                    relative_frame_idx = prompt["frame_idx"] - first_frame_idx
                    predictor.add_new_points(
                        inference_state=inference_state,
                        frame_idx=relative_frame_idx,
                        obj_id=obj_ids[prompt["obj_id"]],
                        points=scaled_points[i],
                        labels=prompt["labels"],
                    )

            # Propagate only the active (newly-drawn) object.
            active_sequence = []
            active_seen_frames = set()
            sam_obj_id = obj_ids[active_ls_id]
            start_relative = obj_prompt_frame[active_ls_id] - first_frame_idx

            logger.info(
                f"Propagating object {active_ls_id} (sam_id={sam_obj_id}) "
                f"from frame {obj_prompt_frame[active_ls_id]} "
                f"to {obj_prompt_frame[active_ls_id] + frames_to_track}"
            )

            with torch.autocast(
                device_type=DEVICE, dtype=torch.bfloat16, enabled=_USE_BFLOAT16
            ):
                predictor.reset_state(inference_state)
                _register_all_prompts()

                for (
                    out_frame_idx,
                    out_obj_ids_sam,
                    out_mask_logits,
                ) in predictor.propagate_in_video(
                    inference_state=inference_state,
                    start_frame_idx=start_relative,
                    max_frame_num_to_track=frames_to_track,
                ):
                    real_frame_idx = out_frame_idx + first_frame_idx
                    for i, out_obj_id in enumerate(out_obj_ids_sam):
                        if out_obj_id != sam_obj_id:
                            continue
                        if real_frame_idx in active_seen_frames:
                            continue
                        active_seen_frames.add(real_frame_idx)

                        mask = (out_mask_logits[i] > 0.0).cpu().numpy()
                        bbox = self.convert_mask_to_bbox(mask)
                        if bbox:
                            active_sequence.append(
                                {
                                    "frame": real_frame_idx + 1,
                                    "x": bbox["x"],
                                    "y": bbox["y"],
                                    "width": bbox["width"],
                                    "height": bbox["height"],
                                    "enabled": True,
                                    "rotation": 0,
                                    "time": real_frame_idx / fps,
                                }
                            )

            # Build a lookup of context sequences keyed by LS object id
            context_sequences = {
                ctx["id"]: ctx["value"]["sequence"] for ctx in context["result"]
            }

            # Emit one result entry per object in context.
            # For the active object: append newly-propagated frames (deduped).
            # For all others: pass their existing sequence through unchanged.
            result_entries = []
            for ls_id in all_obj_ids:
                original_sequence = context_sequences.get(ls_id, [])
                if ls_id == active_ls_id:
                    existing_frames = {s["frame"] for s in original_sequence}
                    new_frames = [
                        s for s in active_sequence if s["frame"] not in existing_frames
                    ]
                    sequence = original_sequence + new_frames
                else:
                    sequence = original_sequence
                result_entries.append(
                    {
                        "value": {
                            "framesCount": frames_count,
                            "duration": duration,
                            "sequence": sequence,
                        },
                        "from_name": from_name,
                        "to_name": to_name,
                        "type": "videorectangle",
                        "origin": "manual",
                        "id": ls_id,
                    }
                )

            prediction = PredictionValue(result=result_entries)
            logger.debug(f"Prediction: {prediction.model_dump()}")

            return ModelResponse(predictions=[prediction])
