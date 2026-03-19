"""PaddleOCR Ray Actor - 基于 OCRProcessor 的 Ray Actor 封装"""
import ray
import json
import logging
from typing import Optional, Union
from pathlib import Path

from src.prelabel.paddleocr.processor import OCRProcessor

logger = logging.getLogger(__name__)


@ray.remote(num_gpus=0.1)
class PaddleOCRActor:
    """
    Ray Actor 用于管理 OCRProcessor 实例
    使用 Actor 的原因：
    1. PaddleOCR 模型加载是重量级操作，应该复用
    2. 避免每次推理都重新加载模型
    3. 支持 GPU 资源绑定（通过 Ray 资源管理）
    内部使用 OCRProcessor 类，只在外层添加 Ray Actor 装饰器
    """
    
    def __init__(
        self,
        paddlex_config: Optional[Union[str, Path]] = None,
        device: str = "gpu",
        paddlex_home: Optional[str] = None,
        actor_id: Optional[Union[int, str]] = None,
        jsonl_output_dir: Optional[Union[str, Path]] = None,
        **ocr_kwargs
    ):
        """
        初始化 PaddleOCR Actor
        
        Args:
            paddlex_config: PaddleOCR 配置文件路径
            device: 设备类型 ("gpu" 或 "cpu")
            paddlex_home: PADDLEX_HOME 环境变量路径
            actor_id: Actor 的唯一标识符，用于生成 jsonl 文件名
            jsonl_output_dir: jsonl 文件输出目录，如果为 None 则不写入 jsonl
            **ocr_kwargs: 其他 PaddleOCR 初始化参数
        """
        # 确保所有路径参数都是字符串，以便 Ray 可以序列化
        if paddlex_config is not None:
            paddlex_config = str(paddlex_config)
        if paddlex_home is not None:
            paddlex_home = str(paddlex_home)
        
        self.processor = OCRProcessor(
            paddlex_config=paddlex_config,
            device=device,
            paddlex_home=paddlex_home,
            **ocr_kwargs
        )
        
        # 设置 jsonl 文件路径
        self.jsonl_file_path = None
        if jsonl_output_dir is not None:
            jsonl_output_dir = Path(jsonl_output_dir)
            jsonl_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 生成 jsonl 文件名
            if actor_id is not None:
                jsonl_filename = f"actor_{actor_id}.jsonl"
            else:
                # 如果没有提供 actor_id，尝试使用 Ray 的 actor id
                try:
                    actor_id = ray.get_runtime_context().get_actor_id()
                    jsonl_filename = f"actor_{actor_id}.jsonl"
                except Exception:
                    # 如果无法获取 actor id，使用时间戳
                    import time
                    jsonl_filename = f"actor_{int(time.time() * 1000000)}.jsonl"
            
            self.jsonl_file_path = jsonl_output_dir / jsonl_filename
            logger.info(f"Actor {actor_id} will write to jsonl file: {self.jsonl_file_path}")
            
            # 确保 jsonl 文件存在（如果不存在则创建空文件）
            # 这样可以确保文件权限正确，并且可以立即看到文件
            try:
                if not self.jsonl_file_path.exists():
                    self.jsonl_file_path.touch()
                    logger.debug(f"Created jsonl file: {self.jsonl_file_path}")
            except Exception as e:
                logger.warning(f"Failed to create jsonl file {self.jsonl_file_path}: {e}")
    
    def infer(
        self,
        image_path: Union[str, Path],
        output_dir: Union[str, Path],
        save_image: bool = True,
        save_json: bool = True,
        **kwargs
    ):
        """
        对图片进行 OCR 推理并保存结果
        
        Args:
            image_path: 图片文件路径
            output_dir: 输出目录
            save_image: 是否保存标注后的图片
            save_json: 是否保存 JSON 结果
            **kwargs: 其他参数
            
        Returns:
            包含处理结果的字典（只包含可序列化的数据）
        """
        # 确保路径参数是字符串，以便 Ray 可以序列化
        image_path = str(image_path)
        output_dir = str(output_dir)
        
        # 调用 OCRProcessor 进行推理
        result = self.processor.infer(
            image_path=image_path,
            output_dir=output_dir,
            save_image=save_image,
            save_json=save_json,
            **kwargs
        )
    
        # 将结果追加到 jsonl 文件（如果配置了 jsonl_output_dir）
        # 注意：同一个 Actor 的所有 infer 调用都会写入同一个 jsonl 文件
        if self.jsonl_file_path is not None:
            try:
                # 构建要写入的 JSON 对象，包含图片路径和结果
                jsonl_entry = result
                # 追加模式写入 jsonl 文件（每行一个 JSON 对象）
                # Ray Actor 是单线程的，所以同一个 Actor 的多个 infer 调用是串行的，不会有并发问题
                with open(self.jsonl_file_path, "a", encoding="utf-8") as f:
                    json_line = json.dumps(jsonl_entry, ensure_ascii=False)
                    f.write(json_line + "\n")
                    f.flush()  # 确保立即写入磁盘
                
                logger.debug(f"Appended result to jsonl file: {self.jsonl_file_path}")
                
            except Exception as e:
                logger.error(f"Failed to write to jsonl file {self.jsonl_file_path}: {e}")
                # 即使 jsonl 写入失败，也不影响返回结果
        
        return result
    
    def get_jsonl_file_path(self) -> Optional[str]:
        """
        获取当前 Actor 的 jsonl 文件路径
        
        Returns:
            jsonl 文件路径，如果未配置则返回 None
        """
        return str(self.jsonl_file_path) if self.jsonl_file_path is not None else None
  
