"""Chat messages of a phase 1 sample, laid out as alpamayo2 trains them (checkpoint config: include_camera_ids,
frame_label = frame_num, token_layout = camera_ts):

  system: "You are a driving assistant that generates safe and accurate actions."
  user:   per camera "<name>: " then per frame "frame i " + image; past trajectory placeholders;
          "output the future trajectory."
  assistant: future trajectory placeholders

With a CoC sentence (phase 2) the prompt asks for the reasoning first ("output the chain-of-thought reasoning of
the driving process, then output the future trajectory.") and the assistant writes
<|cot_start|>sentence<|cot_end|> before the future placeholders (alpamayo2 `construct_cot`).

The trajectory parts and prompt come from alpamayo2 `build_conversation`; the image part is written here because
alpamayo2 names cameras by its own 7-camera ring. Image items hold paths relative to the clip's raw folder.
"""

from __future__ import annotations

from typing import Any

# VF camera -> (order, text name). Order and names follow alpamayo2's ring (cross left 0, front 1, cross right 2,
# rear left 3, rear 4, rear right 5); side cameras come last. Viewing yaw from the VF6_01 calibration.
VF_CAMERAS: dict[str, tuple[int, str]] = {
    "CAM_P_FL": (0, "Front left camera"),  # +50 deg, ~55 deg FOV
    "CAM_P_F": (1, "Front camera"),  # 0 deg, ~55 deg FOV
    "CAM_P_FR": (2, "Front right camera"),  # -50 deg, ~55 deg FOV
    "CAM_P_LB": (3, "Rear left camera"),  # +123 deg, ~90 deg FOV
    "CAM_P_B": (4, "Rear camera"),  # 180 deg, ~55 deg FOV
    "CAM_P_RB": (5, "Rear right camera"),  # -121 deg, ~90 deg FOV
    "CAM_P_L": (6, "Left camera"),  # +107 deg, ~90 deg FOV
    "CAM_P_R": (7, "Right camera"),  # -106 deg, ~90 deg FOV
}


def ordered_cameras(cameras) -> list[str]:
    unknown = [c for c in cameras if c not in VF_CAMERAS]
    if unknown:
        raise KeyError(f"no order/name for cameras {unknown}")
    return sorted(cameras, key=lambda c: VF_CAMERAS[c][0])


def image_items(images: dict[str, list[str]], cameras: list[str] | None = None) -> list[dict[str, str]]:
    """User content for the images: camera name, then "frame i " + image per frame, cameras in VF_CAMERAS order."""
    items = []
    for cam in ordered_cameras(cameras or list(images)):
        items.append({"type": "text", "text": f"{VF_CAMERAS[cam][1]}: "})
        for i, path in enumerate(images[cam]):
            items.append({"type": "text", "text": f"frame {i} "})
            items.append({"type": "image", "image": path})
    return items


def build_messages(images: dict[str, list[str]], num_history_tokens: int, num_future_tokens: int,
                   cameras: list[str] | None = None, cot: str | None = None) -> list[dict[str, Any]]:
    """Training conversation (assistant turn filled with future placeholders) for the given cameras.
    `cot`: the CoC sentence of a phase 2 sample, written by the assistant before the trajectory."""
    from alpamayo2_super.chat_template.conversation import build_conversation

    answer = ["cot", "traj_future"] if cot is not None else ["traj_future"]
    system, user, assistant = build_conversation(
        data={"cot": cot} if cot is not None else {},
        num_tokens_per_history_traj=num_history_tokens,
        num_tokens_per_future_traj=num_future_tokens,
        components_order=["traj_history", "prompt", *answer],
        components_prompt=answer,
        generation_mode=False,
    )
    user["content"] = image_items(images, cameras) + user["content"]
    return [system, user, assistant]
