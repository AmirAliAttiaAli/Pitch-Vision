
import os
import sys
import subprocess
from pathlib import Path

YOUTUBE_URL = "https://www.youtube.com/watch?v=TSIV7SW8nq8"

CLIP_START = "55:30"
CLIP_END = "56:00"

VIDEO_PATH = Path("Test Data/test_video.mp4")



def download_clip():
    VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--force-overwrites",
        "--no-part",

        "--download-sections",
        f"*{CLIP_START}-{CLIP_END}",

        "--force-keyframes-at-cuts",

        # Download video only (no audio)
        "-f",
        "bestvideo[ext=mp4]/bestvideo",

        "--remux-video",
        "mp4",

        "-o",
        str(VIDEO_PATH),
        YOUTUBE_URL,
    ]

    print("Downloading YouTube clip without audio...")
    print(f"URL: {YOUTUBE_URL}")
    print(f"Clip: {CLIP_START} - {CLIP_END}")

    subprocess.run(command, check=True)

    if not VIDEO_PATH.exists():
        raise FileNotFoundError("Video was not downloaded!")

    print(f"Download completed: {VIDEO_PATH}")


if __name__ == "__main__":
    download_clip()

