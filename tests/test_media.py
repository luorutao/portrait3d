import numpy as np
import pytest
from PIL import Image

from portrait3d.errors import InvalidInputError
from portrait3d.media import probe_video, read_frames, read_still, write_png
from portrait3d.synthetic import encode, read_index, scene, stamp_index


def numbered(count, width=640, height=360):
    frames = [scene(width, height, i / count) for i in range(count)]
    for index, frame in enumerate(frames):
        stamp_index(frame, index)
    return frames


def test_index_code_round_trips():
    image = np.zeros((360, 640, 3), np.uint8)
    for index in (0, 1, 7, 8, 2047, 4095):
        stamp_index(image, index)
        assert read_index(image) == index


def test_decoded_pixels_and_order_match_the_source(tmp_path):
    frames = numbered(10)
    encode(tmp_path / "a.mp4", frames)
    info = probe_video(tmp_path / "a.mp4")
    decoded = list(read_frames(tmp_path / "a.mp4", info, (640, 360)))
    assert [i for i, _ in decoded] == list(range(10))
    for (_, image), original in zip(decoded, frames, strict=True):
        # A wrong colour matrix or range shifts channel means by several levels.
        shift = image.mean(axis=(0, 1)) - original.mean(axis=(0, 1))
        assert np.abs(shift).max() < 1.0


def test_sparse_selection_returns_the_requested_frames(tmp_path):
    encode(tmp_path / "a.mp4", numbered(400, 320, 180))
    info = probe_video(tmp_path / "a.mp4")
    wanted = [i for i in range(400) if i % 3 != 1]  # long enough to stress the filter expression
    got = [(i, read_index(f)) for i, f in read_frames(tmp_path / "a.mp4", info, (320, 180), wanted)]
    assert got == [(i, i) for i in wanted]


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_rotation_flag_is_applied(tmp_path, rotate):
    # Store sideways pixels plus the display flag that turns them upright, as phones do.
    upright = numbered(4, 360, 640)
    turns = {90: 3, 180: 2, 270: 1}[rotate]
    stored = [np.ascontiguousarray(np.rot90(f, turns)) for f in upright]
    encode(tmp_path / "r.mov", stored, rotate=rotate)
    info = probe_video(tmp_path / "r.mov")
    assert (info.width, info.height) == (360, 640)
    assert info.rotation_degrees == rotate
    for index, image in read_frames(tmp_path / "r.mov", info, (360, 640)):
        assert read_index(image) == index
        assert np.abs(image.astype(int) - upright[index]).mean() < 6


def test_variable_frame_times_are_kept(tmp_path):
    encode(tmp_path / "v.mp4", numbered(12), setpts="(N/30+floor(N/4)*0.2)/TB")
    info = probe_video(tmp_path / "v.mp4")
    assert info.timestamps_s == pytest.approx([i / 30 + i // 4 * 0.2 for i in range(12)], abs=1e-3)
    assert info.describe()["variable_frame_rate"]
    assert [read_index(f) for _, f in read_frames(tmp_path / "v.mp4", info, (640, 360))] == list(
        range(12)
    )


def test_ten_bit_hlg_is_tone_mapped(tmp_path):
    ramp = np.repeat(np.linspace(10, 245, 640).astype(np.uint8)[None, :, None], 360, axis=0)
    encode(tmp_path / "h.mov", [np.repeat(ramp, 3, axis=2)] * 3, hdr=True)
    info = probe_video(tmp_path / "h.mov")
    assert (info.codec, info.hdr) == ("hevc", "HLG")
    _, image = next(read_frames(tmp_path / "h.mov", info, (640, 360)))
    row = image[180].astype(int)
    assert np.ptp(row, axis=1).max() <= 6  # grey stays grey
    assert np.diff(row[::16, 1]).min() >= 0  # and tones keep their order
    assert row[-1, 1] - row[0, 1] > 100


@pytest.mark.parametrize("content", [b"", b"this is not a video"])
def test_invalid_video_is_rejected(tmp_path, content):
    (tmp_path / "bad.mp4").write_bytes(content)
    with pytest.raises(InvalidInputError):
        probe_video(tmp_path / "bad.mp4")


def test_still_orientation_metadata_and_privacy(tmp_path):
    upright = scene(300, 400, 0.5)
    exif = Image.Exif()
    exif[0x0112] = 6  # stored rotated
    exif[0x010F] = "TestMake"
    exif.get_ifd(0x8825)[1] = "N"  # GPS latitude reference
    exif.get_ifd(0x8769)[0xA431] = "SERIAL123"
    Image.fromarray(np.rot90(upright)).save(tmp_path / "s.jpg", quality=95, exif=exif)
    still = read_still(tmp_path / "s.jpg")
    assert still.pixels.shape == (400, 300, 3)
    assert np.abs(still.pixels.astype(int) - upright).mean() < 8
    assert still.description["camera"] == {"Make": "TestMake"}
    assert still.description["exif_orientation"] == 6


def test_png_keeps_pixels_and_colour_profile(tmp_path):
    from PIL import ImageCms

    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    pixels = scene(64, 48, 0.0)
    write_png(tmp_path / "p.png", pixels, icc)
    with Image.open(tmp_path / "p.png") as image:
        assert np.array_equal(np.asarray(image), pixels)
        assert image.info["icc_profile"] == icc


def test_invalid_still_is_rejected(tmp_path):
    (tmp_path / "bad.jpg").write_bytes(b"nope")
    with pytest.raises(InvalidInputError):
        read_still(tmp_path / "bad.jpg")
