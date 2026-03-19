"""PaddleOCR Ray 管道 - 使用 Actor 对所有输入路径进行 OCR 推理"""
import ray
from pathlib import Path
from typing import List, Union, Optional, Dict
import logging

from src.ray_app.actors.paddleocr_actor import PaddleOCRActor

logger = logging.getLogger(__name__)


def run_paddle_ocr_pipeline(
    image_paths: List[Union[str, Path]],
    output_dir: Union[str, Path],
    num_actors: int = 1,
    paddlex_config: Optional[Union[str, Path]] = None,
    device: str = "gpu",
    paddlex_home: Optional[str] = None,
    save_image: bool = True,
    save_json: bool = True,
    **ocr_kwargs
) -> Dict[str, Dict]:
    """
    使用 Ray Actor 对所有输入的图片路径进行 OCR 推理
    
    Args:
        image_paths: 图片路径列表
        output_dir: 输出目录
        num_actors: Actor 数量（用于并行处理）
        paddlex_config: PaddleOCR 配置文件路径
        device: 设备类型 ("gpu" 或 "cpu")
        paddlex_home: PADDLEX_HOME 环境变量路径
        save_image: 是否保存标注后的图片
        save_json: 是否保存 JSON 结果
        **ocr_kwargs: 其他 PaddleOCR 初始化参数
        
    Returns:
        字典，key 为图片路径，value 为处理结果
    """
    if not image_paths:
        logger.warning("No image paths provided")
        return {}
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建多个 Actor 实例用于并行处理
    logger.info(f"Creating {num_actors} PaddleOCR Actor(s)")
    actors = [
        PaddleOCRActor.remote(
            paddlex_config=paddlex_config,
            device=device,
            paddlex_home=paddlex_home,
            **ocr_kwargs
        )
        for _ in range(num_actors)
    ]
    
    # 将图片路径分配给不同的 Actor（轮询分配）
    tasks = []
    for idx, image_path in enumerate(image_paths):
        image_path = Path(image_path)
        if not image_path.exists():
            logger.warning(f"Image not found: {image_path}, skipping")
            continue
        
        # 为每张图片创建独立的输出目录
        image_output_dir = output_dir / image_path.stem
        
        # 选择 Actor（轮询分配）
        actor = actors[idx % num_actors]
        
        # 提交推理任务
        task = actor.infer.remote(
            image_path=str(image_path),
            output_dir=str(image_output_dir),
            save_image=save_image,
            save_json=save_json
        )
        tasks.append((str(image_path), task))
    
    logger.info(f"Submitted {len(tasks)} OCR inference tasks")
    
    # 等待所有任务完成并收集结果
    results = {}
    for image_path, task in tasks:
        try:
            result = ray.get(task)
            results[image_path] = result
            if result.get("success"):
                logger.info(f"Successfully processed: {image_path}")
            else:
                logger.error(f"Failed to process {image_path}: {result.get('error', 'Unknown error')}")
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            results[image_path] = {
                "success": False,
                "error": str(e),
                "image_path": image_path
            }
    
    logger.info(f"Completed processing {len(results)} images")
    return results


def run_paddle_ocr_pipeline_with_single_actor(
    image_paths: List[Union[str, Path]],
    output_dir: Union[str, Path],
    paddlex_config: Optional[Union[str, Path]] = None,
    device: str = "gpu",
    paddlex_home: Optional[str] = None,
    save_image: bool = True,
    save_json: bool = True,
    **ocr_kwargs
) -> Dict[str, Dict]:
    """
    使用单个 Ray Actor 对所有输入的图片路径进行 OCR 推理（串行处理）
    
    适用于 GPU 资源有限或需要顺序处理的场景
    
    Args:
        image_paths: 图片路径列表
        output_dir: 输出目录
        paddlex_config: PaddleOCR 配置文件路径
        device: 设备类型 ("gpu" 或 "cpu")
        paddlex_home: PADDLEX_HOME 环境变量路径
        save_image: 是否保存标注后的图片
        save_json: 是否保存 JSON 结果
        **ocr_kwargs: 其他 PaddleOCR 初始化参数
        
    Returns:
        字典，key 为图片路径，value 为处理结果
    """
    if not image_paths:
        logger.warning("No image paths provided")
        return {}
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建单个 Actor 实例
    logger.info("Creating single PaddleOCR Actor")
    actor = PaddleOCRActor.remote(
        paddlex_config=paddlex_config,
        device=device,
        paddlex_home=paddlex_home,
        **ocr_kwargs
    )
    
    # 串行处理所有图片
    results = {}
    for image_path in image_paths:
        image_path = Path(image_path)
        if not image_path.exists():
            logger.warning(f"Image not found: {image_path}, skipping")
            continue
        
        # 为每张图片创建独立的输出目录
        image_output_dir = output_dir / image_path.stem
        
        try:
            logger.info(f"Processing: {image_path}")
            result = ray.get(actor.infer.remote(
                image_path=str(image_path),
                output_dir=str(image_output_dir),
                save_image=save_image,
                save_json=save_json
            ))
            results[str(image_path)] = result
            if result.get("success"):
                logger.info(f"Successfully processed: {image_path}")
            else:
                logger.error(f"Failed to process {image_path}: {result.get('error', 'Unknown error')}")
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            results[str(image_path)] = {
                "success": False,
                "error": str(e),
                "image_path": str(image_path)
            }
    
    logger.info(f"Completed processing {len(results)} images")
    return results

