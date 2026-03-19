"""可视化 OCR JSONL 结果 - 在图片上绘制检测框和识别文本"""
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict
import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def draw_ocr_boxes(image: np.ndarray, boxes: List, texts: List[str], scores: List[float]) -> np.ndarray:
    """
    在图片上绘制 OCR 检测框和识别文本
    
    Args:
        image: 输入图片 (numpy array)
        boxes: 检测框坐标列表，每个框是 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 或 [x1, y1, x2, y2]
        texts: 识别文本列表
        scores: 置信度列表
        
    Returns:
        绘制后的图片
    """
    img_vis = image.copy()
    
    for idx, (box, text, score) in enumerate(zip(boxes, texts, scores)):
        # 处理不同格式的 box
        if isinstance(box[0], list):
            # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 格式
            pts = np.array(box, dtype=np.int32)
        else:
            # [x1, y1, x2, y2] 格式，转换为四个角点
            x1, y1, x2, y2 = box
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        
        # 绘制多边形框（绿色）
        cv2.polylines(img_vis, [pts], True, (0, 255, 0), 2)
        
        # 在框的左上角绘制文本和置信度
        text_display = f"{text} ({score:.2f})"
        
        # 计算文本位置（框的左上角上方）
        text_x = int(pts[0][0])
        text_y = int(pts[0][1]) - 10
        if text_y < 20:
            text_y = int(pts[0][1]) + 25
        
        # 绘制文本背景（半透明黑色）
        (text_w, text_h), _ = cv2.getTextSize(text_display, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_vis, 
                     (text_x, text_y - text_h - 5), 
                     (text_x + text_w, text_y + 5), 
                     (0, 0, 0), 
                     -1)
        
        # 绘制文本（白色）
        cv2.putText(img_vis, 
                   text_display, 
                   (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, 
                   (255, 255, 255), 
                   2)
    
    return img_vis


def visualize_jsonl(jsonl_path: Path, output_dir: Path, show_images: bool = False, box_type: str = "rec_polys"):
    """
    可视化 JSONL 文件中的所有 OCR 结果
    
    Args:
        jsonl_path: JSONL 文件路径
        output_dir: 输出目录
        show_images: 是否显示图片（需要GUI环境）
        box_type: 框类型，可选 "rec_polys"（识别框多边形，默认）, "rec_boxes"（识别框矩形）, "dt_polys"（检测框多边形）
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Reading JSONL file: {jsonl_path}")
    
    success_count = 0
    fail_count = 0
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                # 解析 JSON
                data = json.loads(line)
                
                # 检查是否成功
                if not data.get('success', False):
                    logger.warning(f"Line {line_num}: OCR failed - {data.get('error', 'Unknown error')}")
                    fail_count += 1
                    continue
                
                # 获取图片路径
                image_path = Path(data['original_image'])
                if not image_path.exists():
                    logger.error(f"Line {line_num}: Image not found - {image_path}")
                    fail_count += 1
                    continue
                
                # 读取图片
                image = cv2.imread(str(image_path))
                if image is None:
                    logger.error(f"Line {line_num}: Failed to read image - {image_path}")
                    fail_count += 1
                    continue
                
                # 提取 OCR 结果
                result = data.get('result', {})
                res = result.get('res', {})
                
                rec_texts = res.get('rec_texts', [])
                rec_scores = res.get('rec_scores', [])
                
                # 根据 box_type 选择使用哪种框
                if box_type == "rec_boxes":
                    boxes = res.get('rec_boxes', [])
                elif box_type == "dt_polys":
                    boxes = res.get('dt_polys', [])
                else:  # 默认 rec_polys
                    boxes = res.get('rec_polys', [])
                
                if not rec_texts:
                    logger.warning(f"Line {line_num}: No text detected in image - {image_path.name}")
                    fail_count += 1
                    continue
                
                # 绘制 OCR 结果
                logger.info(f"Line {line_num}: Processing {image_path.name} - {len(rec_texts)} text(s) detected (using {box_type})")
                img_vis = draw_ocr_boxes(image, boxes, rec_texts, rec_scores)
                
                # 保存可视化结果
                output_filename = f"vis_{image_path.stem}.jpg"
                output_path = output_dir / output_filename
                cv2.imwrite(str(output_path), img_vis)
                logger.info(f"  Saved visualization to: {output_path}")
                
                # 打印识别的文本
                for i, (text, score) in enumerate(zip(rec_texts, rec_scores)):
                    logger.info(f"  Text {i+1}: {text} (score: {score:.3f})")
                
                success_count += 1
                
                # 如果需要显示图片
                if show_images:
                    cv2.imshow(f'OCR Result - {image_path.name}', img_vis)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                
            except json.JSONDecodeError as e:
                logger.error(f"Line {line_num}: Invalid JSON - {e}")
                fail_count += 1
            except Exception as e:
                logger.error(f"Line {line_num}: Error - {e}")
                fail_count += 1
    
    # 打印统计
    logger.info("=" * 60)
    logger.info("Visualization Summary:")
    logger.info(f"  Total processed: {success_count + fail_count}")
    logger.info(f"  Successfully visualized: {success_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Output directory: {output_dir}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="可视化 OCR JSONL 结果")
    parser.add_argument(
        "--jsonl_file",
        type=str,
        required=True,
        help="JSONL 文件路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录路径"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="是否显示图片（需要GUI环境）"
    )
    parser.add_argument(
        "--box_type",
        type=str,
        default="rec_polys",
        choices=["rec_polys", "rec_boxes", "dt_polys"],
        help="框类型：rec_polys（识别框多边形，默认）、rec_boxes（识别框矩形）、dt_polys（检测框多边形）"
    )
    
    args = parser.parse_args()
    
    jsonl_path = Path(args.jsonl_file)
    output_dir = Path(args.output_dir)
    
    if not jsonl_path.exists():
        logger.error(f"JSONL file not found: {jsonl_path}")
        return
    
    visualize_jsonl(jsonl_path, output_dir, args.show, args.box_type)


if __name__ == "__main__":
    main()

