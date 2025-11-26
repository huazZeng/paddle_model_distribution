"""视频帧提取任务模块 - Ray 远程任务"""
import ray
from pathlib import Path
from typing import List, Union, Optional

from src.preprocessing.ops import extract_frames_ffmpeg, extract_frames_batch


@ray.remote
def extract_frames_task(
    video_path: Union[str, Path],
    output_dir: Union[str, Path],
    fps: Optional[float] = None,
    frame_pattern: str = "frame_%06d.jpg",
    use_multithread: bool = False,
    thread_count: Optional[int] = None,
    quality: int = 2,
    **kwargs
) -> List[str]:
    """
    Ray 远程任务：提取视频帧（仅CPU，不支持GPU）
    
    参数同 extract_frames_ffmpeg
    """
    return extract_frames_ffmpeg(
        video_path=video_path,
        output_dir=output_dir,
        fps=fps,
        frame_pattern=frame_pattern,
        use_multithread=use_multithread,
        thread_count=thread_count,
        quality=quality,
        **kwargs
    )

