import shutil

import pytest

from portrait3d.synthetic import write_demo_clip


@pytest.fixture(scope="session", autouse=True)
def _ffmpeg_present():
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.exit("These tests need ffmpeg and ffprobe", returncode=4)


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    """24 labelled frames, 960x540."""
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    return write_demo_clip(path, count=24, width=960, height=540)
