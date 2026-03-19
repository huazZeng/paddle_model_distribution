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
            init_kwargs = {"device": device,"use_doc_unwarping":False,"text_det_box_thresh":0.4}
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
        save_json: bool = True
    ) -> dict:
        """
        对图片进行 OCR 推理并保存结果
        
        Args:
            image_path: 图片文件路径
            output_dir: 输出目录
            save_image: 是否保存标注后的图片
            save_json: 是否保存 JSON 结果
            
        Returns:
            包含处理结果的字典
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        
        logger.info(f"Processing image: {image_path}")
        logger.info(f"Output directory: {output_dir}")
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result = {
            "original_image": str(image_path),
            "success": False
        }
        
        try:
            # 进行 OCR 预测
            ocr_result = self.ocr.predict(str(image_path))
            
            # 检查结果是否有效（处理 None 或空列表的情况）
            if not ocr_result:
                error_msg = f"OCR returned empty result. Unsupported format or processing failed: {image_path.suffix}"
                logger.debug(error_msg)
                result['success'] = False
                result['error'] = error_msg
                return result
            
            # 使用原图片文件名作为输出文件名（不含扩展名）
            base_name = image_path.stem
        
            # 保存 JSON 结果
            if save_json and ocr_result:
                try:
                    # 遍历所有结果并保存
                    for idx, res in enumerate(ocr_result):
                        if hasattr(res, 'json'):
                            result['result'] = res.json
                            
                except Exception as e:
                    logger.debug(f"Failed to save JSON: {e}")
            
            # 保存标注后的图片
            if save_image and ocr_result:
                try:
                    # 遍历所有结果并保存图片
                    for idx, res in enumerate(ocr_result):
                        if hasattr(res, 'save_to_img'):
                            # 直接保存到指定目录，PaddleOCR 会使用原文件名
                            res.save_to_img(str(output_dir))
                            
                            # 确定保存的文件路径（PaddleOCR 通常保存为 .jpg）
                            saved_img_file = output_dir / f"{base_name}.jpg"
                            
                            # 如果不是 .jpg，尝试查找其他扩展名
                            if not saved_img_file.exists():
                                for ext in ['.jpeg', '.png', image_path.suffix]:
                                    potential_file = output_dir / f"{base_name}{ext}"
                                    if potential_file.exists():
                                        saved_img_file = potential_file
                                        break
                            
                            if saved_img_file.exists():
                                result['image_path'] = str(saved_img_file)
                                logger.info(f"Saved annotated image to {saved_img_file}")
                            else:
                                logger.warning(f"Could not find saved image for {image_path}")
                except Exception as e:
                    logger.debug(f"Failed to save image: {e}")
            
            result['success'] = True
            # 不返回原始的 ocr_result 对象，因为它可能包含不可序列化的内容
            # 如果需要结果数据，可以从保存的 JSON 文件中读取
            # saved_paths["result"] = ocr_result  # 注释掉以避免序列化问题
            return result
            
        except Exception as e:
            logger.debug(f"OCR inference failed for {image_path}: {e}")
            result['success'] = False
            result['error'] = str(e)
            return result
    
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
                logger.debug(f"Failed to process {image_path}: {e}")
                results[str(image_path)] = {
                    "success": False,
                    "error": str(e),
                    "image_path": str(image_path)
                }
        
        return results

