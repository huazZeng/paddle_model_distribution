"""从 OCR JSONL 结果中提取未识别出字符或置信度都为0的图片"""
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def should_extract(data: Dict) -> bool:
    """
    判断是否应该提取该图片
    
    前提条件：success 必须为 true
    提取条件：
    1. 没有被识别出字符（rec_texts 为空）
    2. 或者识别出的置信度都为0（rec_scores 都为0）
    
    Args:
        data: JSONL 中的一条记录
        
    Returns:
        是否应该提取
    """
    # 必须确保 success 为 true
    if data.get('success') is not True:
        return False
    
    # 获取 OCR 结果
    result = data.get('result', {})
    res = result.get('res', {})
    
    rec_texts = res.get('rec_texts', [])
    rec_scores = res.get('rec_scores', [])
    
    # 条件1: 没有识别出字符
    if not rec_texts or len(rec_texts) == 0:
        return True
    
    # 条件2: 所有置信度都为0
    if rec_scores and len(rec_scores) > 0:
        if all(score == 0.0 for score in rec_scores):
            return True
    
    return False


def extract_no_text_images(input_jsonl: Path, output_jsonl: Path):
    """
    从输入 JSONL 中提取符合条件的图片路径到输出 JSONL
    
    Args:
        input_jsonl: 输入 JSONL 文件路径
        output_jsonl: 输出 JSONL 文件路径
    """
    logger.info(f"Reading input JSONL file: {input_jsonl}")
    
    extracted_count = 0
    total_count = 0
    
    # 确保输出目录存在
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    
    with open(input_jsonl, 'r', encoding='utf-8') as f_in, \
         open(output_jsonl, 'w', encoding='utf-8') as f_out:
        
        for line_num, line in enumerate(f_in, 1):
            line = line.strip()
            if not line:
                continue
            
            total_count += 1
            
            try:
                # 解析 JSON
                data = json.loads(line)
                
                # 判断是否应该提取
                if should_extract(data):
                    # 获取图片路径
                    image_path = data.get('original_image', '')
                    if image_path:
                        # 写入输出文件，格式为 {"image_path": "..."}
                        output_data = {"image_path": image_path}
                        f_out.write(json.dumps(output_data, ensure_ascii=False) + '\n')
                        extracted_count += 1
                        logger.debug(f"Line {line_num}: Extracted - {Path(image_path).name}")
                
            except json.JSONDecodeError as e:
                logger.error(f"Line {line_num}: Invalid JSON - {e}")
            except Exception as e:
                logger.error(f"Line {line_num}: Error - {e}")
    
    # 打印统计信息
    logger.info("=" * 60)
    logger.info("Extraction Summary:")
    logger.info(f"  Total records processed: {total_count}")
    logger.info(f"  Extracted images: {extracted_count}")
    logger.info(f"  Output file: {output_jsonl}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="从 OCR JSONL 结果中提取未识别出字符或置信度都为0的图片")
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="输入 JSONL 文件路径"
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        required=True,
        help="输出 JSONL 文件路径（只包含 image_path 字段）"
    )
    
    args = parser.parse_args()
    
    input_jsonl = Path(args.input_jsonl)
    output_jsonl = Path(args.output_jsonl)
    
    if not input_jsonl.exists():
        logger.error(f"Input JSONL file not found: {input_jsonl}")
        return
    
    extract_no_text_images(input_jsonl, output_jsonl)


if __name__ == "__main__":
    main()

