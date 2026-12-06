import asyncio
import os
import shutil
import subprocess

import edge_tts

_SILENT_CACHE: str | None = None


async def _ensure_silent_mp3(work_dir: str) -> str:
    """Create (once per process) a silent 1-second MP3 for offline TTS fallback."""
    global _SILENT_CACHE
    if _SILENT_CACHE is None:
        _SILENT_CACHE = os.path.join(work_dir, "silent.mp3")
        if not os.path.exists(_SILENT_CACHE):
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                "-t", "1", "-q:a", "9", "-acodec", "libmp3lame", _SILENT_CACHE,
                "-y",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.wait()
    return _SILENT_CACHE


async def generate_narration_audio(text: str, out_path: str, voice: str = "en-US-AriaNeural") -> bool:
    """Generate narration.mp3 via edge-tts. Returns False if offline/unavailable."""
    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(out_path)
        return True
    except Exception:
        return False


async def get_audio_duration(audio_path: str) -> float:
    """Return audio duration in seconds via ffprobe, or 0.0 if unavailable."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
        return float(stdout.strip() or 0.0)
    except Exception:
        return 0.0


async def tts_with_duration(text: str, work_dir: str, voice: str = "en-US-AriaNeural") -> tuple[str, float]:
    """Generate narration and return (audio_path, durationSec). Never crashes offline."""
    audio_path = os.path.join(work_dir, "narration.mp3")
    ok = await generate_narration_audio(text, audio_path, voice)
    if not ok or not os.path.exists(audio_path):
        silent = await _ensure_silent_mp3(work_dir)
        shutil.copyfile(silent, audio_path)
    dur = await get_audio_duration(audio_path)
    duration_sec = max(6.0, round(dur + 0.8, 2))
    return audio_path, duration_sec
