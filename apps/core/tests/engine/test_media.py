"""Media helpers: sniffing audio, reading WAV headers, finding the speech engine."""

from __future__ import annotations

import struct

import pytest
from core.engine import media
from core.engine.media import sniff_audio
from core.testing.media_fakes import mp4_bytes


def wav(
    seconds: float = 1.0, rate: int = 24000, channels: int = 1, bits: int = 16, fmt: int = 1, extensible: bool = False,
    extra_chunk: bool = False,
) -> bytes:
    width = bits // 8
    frames = int(seconds * rate)
    data = b"\x00" * (frames * channels * width)
    if extensible:
        sub = struct.pack("<H", fmt) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        body = struct.pack("<HHIIHH", 0xFFFE, channels, rate, rate * channels * width, channels * width, bits)
        body += struct.pack("<HHI", 22, bits, 0) + sub
    else:
        body = struct.pack("<HHIIHH", fmt, channels, rate, rate * channels * width, channels * width, bits)
    chunks = b"fmt " + struct.pack("<I", len(body)) + body
    if extra_chunk:
        chunks += b"LIST" + struct.pack("<I", 5) + b"abcde" + b"\x00"  # odd size: padded
    chunks += b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


@pytest.mark.parametrize(
    "head, kind",
    [(b"RIFF\x00\x00\x00\x00WAVEfmt ", "wav")],
)
def test_sniff_audio(head: bytes, kind: str | None) -> None:
    assert sniff_audio(head) == kind


def test_timeline_of_a_single_scene_is_its_own_length() -> None:
    t = media.plan_timeline([5.0], 0.5)
    assert t.clip_lengths == (5.0,) and t.offsets == () and t.starts == (0.0,) and t.total == 5.0


@pytest.mark.parametrize("cut", [0])
def test_mp4_info_of_a_truncated_file_is_none(cut: int) -> None:
    assert media.mp4_info(mp4_bytes()[:cut]) is None


def test_mp4_info_of_a_zero_track_timescale_is_none() -> None:
    assert media.mp4_info(mp4_bytes(track_timescale=0)) is None
