"""PaddleOCR Ray Actor - 基于 OCRProcessor 的 Ray Actor 封装"""
import ray
from typing import Optional, Union
from pathlib import Path

from src.prelabel.paddleocr.processor import OCRProcessor


@ray.remote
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
        **ocr_kwargs
    ):
        """
        初始化 PaddleOCR Actor
        
        Args:
            paddlex_config: PaddleOCR 配置文件路径
            device: 设备类型 ("gpu" 或 "cpu")
            paddlex_home: PADDLEX_HOME 环境变量路径
            **ocr_kwargs: 其他 PaddleOCR 初始化参数
        """
        self.processor = OCRProcessor(
            paddlex_config=paddlex_config,
            device=device,
            paddlex_home=paddlex_home,
            **ocr_kwargs
        )
    
    def predict(
        self,
        image_path: Union[str, Path]
    ):
        """
        对单张图片进行 OCR 预测
        
        Args:
            image_path: 图片文件路径
            
        Returns:
            OCR 结果列表
        """
        # 直接调用 processor 的 ocr 对象进行预测
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        return self.processor.ocr.predict(str(image_path))
    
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
            包含处理结果的字典
        """
        return self.processor.infer(
            image_path=image_path,
            output_dir=output_dir,
            save_image=save_image,
            save_json=save_json,
            **kwargs
        )
    
    def predict_batch(
        self,
        image_paths: list
    ) -> dict:
        """
        批量预测多张图片（仅预测，不保存）
        
        Args:
            image_paths: 图片路径列表
            
        Returns:
            字典，key 为图片路径，value 为 OCR 结果
        """
        results = {}
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                results[str(image_path)] = result
            except Exception as e:
                results[str(image_path)] = None
        return results
    
    def infer_batch(
        self,
        image_paths: list,
        output_base_dir: Union[str, Path],
        save_image: bool = True,
        save_json: bool = True,
        **kwargs
    ) -> dict:
        """
        批量处理多张图片（预测并保存）
        
        Args:
            image_paths: 图片路径列表
            output_base_dir: 输出基础目录
            save_image: 是否保存标注图片
            save_json: 是否保存 JSON
            **kwargs: 其他参数
            
        Returns:
            字典，key 为图片路径，value 为处理结果
        """
        return self.processor.infer_batch(
            image_paths=image_paths,
            output_base_dir=output_base_dir,
            save_image=save_image,
            save_json=save_json,
            **kwargs
        )

