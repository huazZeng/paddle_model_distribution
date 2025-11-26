"""PaddleOCR 结果处理模块 - 保存图片和 JSON"""
import os
import logging
from pathlib import Path
from typing import List, Union, Optional

logger = logging.getLogger(__name__)


class OCRProcessor:
    """
    OCR 处理器 - 初始化模型，进行推理并保存结果
    
    与 PaddleOCRActor 保持一致的结构：
    - __init__: 初始化模型
    - infer: 推理方法
    """
    
    def __init__(
        self,
        paddlex_config: Optional[Union[str, Path]] = None,
        device: str = "gpu",
        paddlex_home: Optional[str] = None,
        **ocr_kwargs
    ):
        """
        初始化 OCR 处理器
        
        Args:
            paddlex_config: PaddleOCR 配置文件路径
            device: 设备类型 ("gpu" 或 "cpu")
            paddlex_home: PADDLEX_HOME 环境变量路径
            **ocr_kwargs: 其他 PaddleOCR 初始化参数
        """
        try:
            from paddleocr import PaddleOCR
            
            # 设置 PADDLEX_HOME 环境变量
            if paddlex_home:
                os.environ["PADDLEX_HOME"] = str(paddlex_home)
                logger.info(f"Set PADDLEX_HOME to {paddlex_home}")
            
            # 构建初始化参数
            init_kwargs = {"device": device}
            if paddlex_config:
                init_kwargs["paddlex_config"] = str(paddlex_config)
            init_kwargs.update(ocr_kwargs)
            
            logger.info(f"Initializing PaddleOCR with device={device}, config={paddlex_config}")
            self.ocr = PaddleOCR(**init_kwargs)
            logger.info("PaddleOCR initialized successfully")
            
        except ImportError:
            raise ImportError("paddleocr is not installed. Please install it first.")
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {e}")
            raise
    
    def infer(
        self,
        image_path: Union[str, Path],
        output_dir: Union[str, Path],
        save_image: bool = True,
        save_json: bool = True,
        image_suffix: Optional[str] = None,
        json_suffix: str = ".json"
    ) -> dict:
        """
        对图片进行 OCR 推理并保存结果
        
        Args:
            image_path: 图片文件路径
            output_dir: 输出目录
            save_image: 是否保存标注后的图片
            save_json: 是否保存 JSON 结果
            image_suffix: 输出图片文件名后缀，None 时使用原文件名
            json_suffix: JSON 文件后缀
            
        Returns:
            包含处理结果的字典
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = {
            "image_path": None,
            "json_path": None,
            "original_image": str(image_path),
            "success": False
        }
        
        try:
            # 进行 OCR 预测
            ocr_result = self.ocr.predict(str(image_path))
            
            # 确定输出文件名（不含扩展名）
            if image_suffix:
                base_name = image_suffix
            else:
                base_name = image_path.stem
            
            # 保存 JSON 结果
            if save_json and ocr_result:
                try:
                    # 遍历所有结果并保存
                    for idx, res in enumerate(ocr_result):
                        if hasattr(res, 'save_to_json'):
                            # 保存 JSON（PaddleOCR 的 save_to_json 会自动生成文件名）
                            res.save_to_json(str(output_dir))
                            # 尝试确定保存的文件名（PaddleOCR 通常使用原文件名）
                            json_file = output_dir / f"{base_name}{json_suffix}"
                            saved_paths["json_path"] = str(json_file)
                            logger.info(f"Saved JSON to {output_dir}")
                except Exception as e:
                    logger.error(f"Failed to save JSON: {e}")
            
            # 保存标注后的图片
            if save_image and ocr_result:
                try:
                    # 遍历所有结果并保存图片
                    for idx, res in enumerate(ocr_result):
                        if hasattr(res, 'save_to_img'):
                            # 保存图片（PaddleOCR 的 save_to_img 会自动生成文件名）
                            res.save_to_img(str(output_dir))
                            # 尝试确定保存的文件名
                            img_file = output_dir / f"{base_name}.jpg"
                            saved_paths["image_path"] = str(img_file)
                            logger.info(f"Saved annotated image to {output_dir}")
                except Exception as e:
                    logger.error(f"Failed to save image: {e}")
            
            saved_paths["success"] = True
            saved_paths["result"] = ocr_result
            return saved_paths
            
        except Exception as e:
            logger.error(f"OCR inference failed for {image_path}: {e}")
            saved_paths["success"] = False
            saved_paths["error"] = str(e)
            return saved_paths
    
    def infer_batch(
        self,
        image_paths: List[Union[str, Path]],
        output_base_dir: Union[str, Path],
        save_image: bool = True,
        save_json: bool = True,
        **kwargs
    ) -> dict:
        """
        批量处理多张图片
        
        Args:
            image_paths: 图片路径列表
            output_base_dir: 输出基础目录
            save_image: 是否保存标注图片
            save_json: 是否保存 JSON
            **kwargs: 传递给 infer 的其他参数
            
        Returns:
            字典，key 为图片路径，value 为处理结果
        """
        output_base_dir = Path(output_base_dir)
        results = {}
        
        for image_path in image_paths:
            image_path = Path(image_path)
            # 为每张图片创建独立的输出目录
            image_output_dir = output_base_dir / image_path.stem
            
            try:
                result = self.infer(
                    image_path=image_path,
                    output_dir=image_output_dir,
                    save_image=save_image,
                    save_json=save_json,
                    **kwargs
                )
                results[str(image_path)] = result
            except Exception as e:
                logger.error(f"Failed to process {image_path}: {e}")
                results[str(image_path)] = {
                    "success": False,
                    "error": str(e),
                    "image_path": str(image_path)
                }
        
        return results

