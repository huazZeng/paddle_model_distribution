"""LayoutDetection Ray Actor - 基于 LayoutProcessor 的 Ray Actor 封装"""
import ray
import json
import logging
from typing import Optional, Union
from pathlib import Path

from src.prelabel.paddleocr.paddle_structure import LayoutProcessor

logger = logging.getLogger(__name__)


@ray.remote(num_gpus=0.1)
class LayoutDetectionActor:
    """
    Ray Actor 用于管理 LayoutProcessor 实例
    使用 Actor 的原因：
    1. LayoutDetection 模型加载是重量级操作，应该复用
    2. 避免每次推理都重新加载模型
    3. 支持 GPU 资源绑定（通过 Ray 资源管理）
    内部使用 LayoutProcessor 类，只在外层添加 Ray Actor 装饰器
    """
    
    def __init__(
        self,
        model_name: str = "PP-DocLayoutV2",
        device: str = "gpu",
        paddlex_home: Optional[str] = None,
        actor_id: Optional[Union[int, str]] = None,
        jsonl_output_dir: Optional[Union[str, Path]] = None,
        **layout_kwargs
    ):
        """
        初始化 LayoutDetection Actor
        
        Args:
            model_name: 版面分析模型名称，默认为 "PP-DocLayoutV2"
            device: 设备类型 ("gpu" 或 "cpu")
            paddlex_home: PADDLEX_HOME 环境变量路径
            actor_id: Actor 的唯一标识符，用于生成 jsonl 文件名
            jsonl_output_dir: jsonl 文件输出目录，如果为 None 则不写入 jsonl
            **layout_kwargs: 其他 LayoutDetection 初始化参数
        """
        # 确保所有路径参数都是字符串，以便 Ray 可以序列化
        if paddlex_home is not None:
            paddlex_home = str(paddlex_home)
        
        self.processor = LayoutProcessor(
            model_name=model_name,
            device=device,
            paddlex_home=paddlex_home,
            **layout_kwargs
        )
        
        # 设置 jsonl 文件路径
        self.jsonl_file_path = None
        if jsonl_output_dir is not None:
            jsonl_output_dir = Path(jsonl_output_dir)
            jsonl_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 生成 jsonl 文件名
            if actor_id is not None:
                jsonl_filename = f"layout_actor_{actor_id}.jsonl"
            else:
                # 如果没有提供 actor_id，尝试使用 Ray 的 actor id
                try:
                    actor_id = ray.get_runtime_context().get_actor_id()
                    jsonl_filename = f"layout_actor_{actor_id}.jsonl"
                except Exception:
                    # 如果无法获取 actor id，使用时间戳
                    import time
                    jsonl_filename = f"layout_actor_{int(time.time() * 1000000)}.jsonl"
            
            self.jsonl_file_path = jsonl_output_dir / jsonl_filename
            logger.info(f"LayoutDetectionActor {actor_id} will write to jsonl file: {self.jsonl_file_path}")
            
            # 确保 jsonl 文件存在（如果不存在则创建空文件）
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
        batch_size: int = 1,
        layout_nms: bool = True,
        save_image: bool = True,
        save_json: bool = True,
        **kwargs
    ):
        """
        对图片进行版面分析推理并保存结果
        
        Args:
            image_path: 图片文件路径
            output_dir: 输出目录
            batch_size: 批处理大小
            layout_nms: 是否使用 NMS
            save_image: 是否保存标注后的图片
            save_json: 是否保存 JSON 结果
            **kwargs: 其他参数
            
        Returns:
            包含处理结果的字典（只包含可序列化的数据）
        """
        # 确保路径参数是字符串，以便 Ray 可以序列化
        image_path = str(image_path)
        output_dir = str(output_dir)
        
        # 调用 LayoutProcessor 进行推理
        result = self.processor.infer(
            image_path=image_path,
            output_dir=output_dir,
            batch_size=batch_size,
            layout_nms=layout_nms,
            save_image=save_image,
            save_json=save_json,
            **kwargs
        )
    
        # 将结果追加到 jsonl 文件（如果配置了 jsonl_output_dir）
        if self.jsonl_file_path is not None:
            try:
                jsonl_entry = result
                # 追加模式写入 jsonl 文件
                # Ray Actor 是单线程的，所以同一个 Actor 的多个 infer 调用是串行的，不会有并发问题
                with open(self.jsonl_file_path, "a", encoding="utf-8") as f:
                    json_line = json.dumps(jsonl_entry, ensure_ascii=False)
                    f.write(json_line + "\n")
                    f.flush()
                
                logger.debug(f"Appended result to jsonl file: {self.jsonl_file_path}")
                
            except Exception as e:
                logger.error(f"Failed to write to jsonl file {self.jsonl_file_path}: {e}")
        
        return result
    
    def get_jsonl_file_path(self) -> Optional[str]:
        """
        获取当前 Actor 的 jsonl 文件路径
        
        Returns:
            jsonl 文件路径，如果未配置则返回 None
        """
        return str(self.jsonl_file_path) if self.jsonl_file_path is not None else None
