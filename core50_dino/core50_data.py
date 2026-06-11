"""CORe50 clip indexing (test sessions only). Mirrors My_code/datasets/core50.py."""

from __future__ import annotations

import os
from dataclasses import dataclass

from PIL import Image

CORE50_TRAIN_SESSIONS = (1, 2, 4, 5, 6, 8, 9, 11)
CORE50_TEST_SESSIONS = (3, 7, 10)

CORE50_OBJECT_NAMES = [
    "plug_adapter1", "plug_adapter2", "plug_adapter3", "plug_adapter4", "plug_adapter5",
    "mobile_phone1", "mobile_phone2", "mobile_phone3", "mobile_phone4", "mobile_phone5",
    "scissor1", "scissor2", "scissor3", "scissor4", "scissor5",
    "light_bulb1", "light_bulb2", "light_bulb3", "light_bulb4", "light_bulb5",
    "can1", "can2", "can3", "can4", "can5",
    "glasses1", "glasses2", "glasses3", "glasses4", "glasses5",
    "ball1", "ball2", "ball3", "ball4", "ball5",
    "marker1", "marker2", "marker3", "marker4", "marker5",
    "cup1", "cup2", "cup3", "cup4", "cup5",
    "remote_control1", "remote_control2", "remote_control3", "remote_control4", "remote_control5",
]

CORE50_CATEGORY_NAMES = [
    "plug_adapter", "mobile_phone", "scissor", "light_bulb", "can",
    "glasses", "ball", "marker", "cup", "remote_control",
]


@dataclass(frozen=True)
class ClipRef:
    session: int
    object_id: int  # 1..50
    start_frame: int
    label: int  # 0..49 object-level

    @property
    def object_name(self) -> str:
        return CORE50_OBJECT_NAMES[self.label]

    @property
    def category_name(self) -> str:
        return CORE50_CATEGORY_NAMES[self.label // 5]

    @property
    def category_index(self) -> int:
        return self.label // 5

    @property
    def instance_index(self) -> int:
        return self.label % 5


def object_names_for_category(category: str) -> list[str]:
    return [n for n in CORE50_OBJECT_NAMES if n.startswith(category)]


def frame_dir(data_root: str, session: int, object_id: int) -> str:
    return os.path.join(data_root, "core50_128x128", f"s{session}", f"o{object_id}")


def list_clips(
    data_root: str,
    *,
    t_frames: int = 8,
    clip_stride: int = 8,
    sessions: tuple[int, ...],
    object_ids: tuple[int, ...] | None = None,
) -> list[ClipRef]:
    """Enumerate all valid clips for the given sessions."""
    clips: list[ClipRef] = []
    objs = object_ids if object_ids is not None else tuple(range(1, 51))

    for ses in sessions:
        for obj in objs:
            obj_dir = frame_dir(data_root, ses, obj)
            if not os.path.isdir(obj_dir):
                continue
            files = sorted(f for f in os.listdir(obj_dir) if f.endswith(".png"))
            last_start = len(files) - t_frames
            if last_start < 0:
                continue
            label = obj - 1
            for start in range(0, last_start + 1, clip_stride):
                clips.append(ClipRef(session=ses, object_id=obj, start_frame=start, label=label))
    return clips


def list_test_clips(
    data_root: str,
    *,
    t_frames: int = 8,
    clip_stride: int = 8,
    sessions: tuple[int, ...] = CORE50_TEST_SESSIONS,
    object_ids: tuple[int, ...] | None = None,
) -> list[ClipRef]:
    return list_clips(
        data_root,
        t_frames=t_frames,
        clip_stride=clip_stride,
        sessions=sessions,
        object_ids=object_ids,
    )


def load_clip_frames(
    data_root: str,
    clip: ClipRef,
    *,
    t_frames: int = 8,
) -> list[Image.Image]:
    obj_dir = frame_dir(data_root, clip.session, clip.object_id)
    files = sorted(f for f in os.listdir(obj_dir) if f.endswith(".png"))
    paths = [os.path.join(obj_dir, files[clip.start_frame + k]) for k in range(t_frames)]
    return [Image.open(p).convert("RGB") for p in paths]


def middle_frame(frames: list[Image.Image]) -> Image.Image:
    return frames[len(frames) // 2]
