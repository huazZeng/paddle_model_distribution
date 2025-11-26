"""预处理操作模块 - 纯函数实现"""
import os
import subprocess
import logging
from pathlib import Path
from typing import Optional, List, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


def extract_frames_ffmpeg(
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
    使用 ffmpeg 从视频中提取帧（仅CPU，不支持GPU参数）
    
    Args:
        video_path: 输入视频文件路径
        output_dir: 输出目录路径
        fps: 提取帧率，None 表示提取所有帧
        frame_pattern: 输出帧文件名模式，默认 "frame_%06d.jpg"
        use_multithread: 是否使用多线程（ffmpeg 内部多线程）
        thread_count: 线程数量，None 时自动选择
        quality: JPEG 质量 (1-31, 2 为高质量)
        **kwargs: 其他 ffmpeg 参数
        
    Returns:
        提取的帧文件路径列表
        
    Raises:
        FileNotFoundError: 视频文件不存在
        subprocess.CalledProcessError: ffmpeg 执行失败
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 构建 ffmpeg 命令（CPU版本，不带GPU相关参数）
    cmd = ["ffmpeg", "-i", str(video_path)]
    
    # 多线程配置
    if use_multithread:
        if thread_count is None:
            # 自动选择线程数（CPU 核心数）
            import multiprocessing
            thread_count = multiprocessing.cpu_count()
        cmd.extend(["-threads", str(thread_count)])
        logger.info(f"Using multithreading ({thread_count} threads)")

    # 帧率控制
    if fps is not None:
        cmd.extend(["-r", str(fps)])
    
    # 输出配置
    output_pattern = str(output_dir / frame_pattern)
    cmd.extend([
        "-q:v", str(quality),  # JPEG 质量
        "-y",  # 覆盖输出文件
        output_pattern
    ])
    
    # 添加额外参数
    for key, value in kwargs.items():
        if key.startswith("-"):
            cmd.append(key)
            if value is not None:
                cmd.append(str(value))
        else:
            cmd.extend([f"-{key}", str(value)])
    
    logger.info(f"Extracting frames from {video_path} to {output_dir}")
    logger.debug(f"FFmpeg command: {' '.join(cmd)}")
    
    try:
        # 执行 ffmpeg 命令
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        # 收集提取的帧文件路径
        frame_files = sorted(output_dir.glob(frame_pattern.replace("%06d", "*")))
        frame_paths = [str(f) for f in frame_files]
        
        logger.info(f"Successfully extracted {len(frame_paths)} frames")
        return frame_paths
        
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg failed: {e.stderr}")
        raise
    except Exception as e:
        logger.error(f"Error extracting frames: {e}")
        raise


def extract_frames_batch(
    video_paths: List[Union[str, Path]],
    output_base_dir: Union[str, Path],
    max_workers: int = 4,
    **extract_kwargs
) -> dict:
    """
    批量提取多个视频的帧（使用多进程/多线程，CPU）
    
    Args:
        video_paths: 视频文件路径列表
        output_base_dir: 输出基础目录
        max_workers: 最大并发数
        **extract_kwargs: 传递给 extract_frames_ffmpeg 的参数
        
    Returns:
        字典，key 为视频路径，value 为提取的帧路径列表
    """
    output_base_dir = Path(output_base_dir)
    results = {}
    
    def extract_single(video_path):
        video_path = Path(video_path)
        # 为每个视频创建独立的输出目录
        video_output_dir = output_base_dir / video_path.stem
        try:
            frames = extract_frames_ffmpeg(
                video_path,
                video_output_dir,
                **extract_kwargs
            )
            return str(video_path), frames
        except Exception as e:
            logger.error(f"Failed to extract frames from {video_path}: {e}")
            return str(video_path), []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_video = {
            executor.submit(extract_single, vp): vp 
            for vp in video_paths
        }
        
        for future in as_completed(future_to_video):
            video_path, frames = future.result()
            results[video_path] = frames
    
    return results

