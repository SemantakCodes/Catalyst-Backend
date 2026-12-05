import asyncio
import os
import subprocess
import tempfile

import edge_tts


async def generate_narration_audio(text: str, out_path: str) -> bool:
    """Generate narration.mp3 via edge-tts. Returns False if offline/unavailable."""
    try:
        communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
        await communicate.save(out_path)
        return True
    except Exception:
        # Write a silent 1-second MP3 as fallback so downstream never crashes.
        silent = os.path.join(os.path.dirname(out_path), "silent.mp3")
        if not os.path.exists(silent):
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                "-t", "1", "-q:a", "9", "-acodec", "libmp3lame", silent,
                "-y",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.wait()
        if os.path.exists(silent):
            import shutil
            shutil.copyfile(silent, out_path)
            return True
        return False


async def get_audio_duration(audio_path: str) -> float:
    """Return audio duration in seconds via ffprobe, or 0.0 if unavailable."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        return float(stdout.strip() or 0.0)
    except Exception:
        return 0.0


async def tts_with_duration(text: str, work_dir: str) -> tuple[str, float]:
    """Generate narration and return (audio_path, durationSec)."""
    audio_path = os.path.join(work_dir, "narration.mp3")
    ok = await generate_narration_audio(text, audio_path)
    if not ok or not os.path.exists(audio_path):
        # silent fallback
        silent = os.path.join(work_dir, "narration.mp3")
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
            "-t", "1", "-q:a", "9", "-acodec", "libmp3lame", silent,
            "-y",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        audio_path = silent
    dur = await get_audio_duration(audio_path)
    duration_sec = max(6.0, round(dur + 0.8, 2))
    return audio_path, duration_sec
