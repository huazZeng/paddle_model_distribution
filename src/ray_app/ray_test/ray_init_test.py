"""Ray PaddleOCR Actor Pool Test"""
import ray
from pathlib import Path

from src.ray_app.actors.paddleocr_actor import PaddleOCRActor


@ray.remote
class PaddleOCRPool:
    """
    PaddleOCR Actor 池，管理多个 PaddleOCRActor 实例
    避免重复创建模型，提高推理效率
    """
    def __init__(
        self, 
        num_workers=4,
        paddlex_config=None,
        device="gpu",
        paddlex_home=None,
        **ocr_kwargs
    ):
        """
        初始化 PaddleOCR Actor 池
        
        Args:
            num_workers: Actor 数量
            paddlex_config: PaddleOCR 配置文件路径
            device: 设备类型 ("gpu" 或 "cpu")
            paddlex_home: PADDLEX_HOME 环境变量路径
            **ocr_kwargs: 其他 PaddleOCR 初始化参数
        """
        # 池子里维护一批 PaddleOCRActor，只在 __init__ 创建一次
        self.workers = [
            PaddleOCRActor.remote(
                paddlex_config=paddlex_config,
                device=device,
                paddlex_home=paddlex_home,
                **ocr_kwargs
            ) 
            for _ in range(num_workers)
        ]
        self.idx = 0
        print(f"✓ 已创建 {num_workers} 个 PaddleOCR Actor 实例")

    def submit_predict(self, image_path):
        """
        提交单张图片预测任务
        
        Args:
            image_path: 图片路径
            
        Returns:
            Ray ObjectRef
        """
        # 简单轮询分发到不同 worker
        worker = self.workers[self.idx % len(self.workers)]
        self.idx += 1
        return worker.predict.remote(image_path)
    
    def submit_infer(self, image_path, output_dir, save_image=True, save_json=True, **kwargs):
        """
        提交单张图片推理任务（带保存）
        
        Args:
            image_path: 图片路径
            output_dir: 输出目录
            save_image: 是否保存标注图片
            save_json: 是否保存 JSON
            **kwargs: 其他参数
            
        Returns:
            Ray ObjectRef
        """
        worker = self.workers[self.idx % len(self.workers)]
        self.idx += 1
        return worker.infer.remote(
            image_path=image_path,
            output_dir=output_dir,
            save_image=save_image,
            save_json=save_json,
            **kwargs
        )

    def map_predict(self, image_paths):
        """
        批量预测多张图片
        
        Args:
            image_paths: 图片路径列表
            
        Returns:
            Ray ObjectRef 列表
        """
        # 一次性提交一批任务
        refs = [self.submit_predict(img) for img in image_paths]
        return refs
    
    def map_infer(self, image_paths, output_dir, save_image=True, save_json=True, **kwargs):
        """
        批量推理多张图片（带保存）
        
        Args:
            image_paths: 图片路径列表
            output_dir: 输出目录
            save_image: 是否保存标注图片
            save_json: 是否保存 JSON
            **kwargs: 其他参数
            
        Returns:
            Ray ObjectRef 列表
        """
        refs = [
            self.submit_infer(img, output_dir, save_image, save_json, **kwargs) 
            for img in image_paths
        ]
        return refs


if __name__ == "__main__":
    # 本地调试就 ray.init()，连远程集群就 ray.init("ray://<head-ip>:10001")
    ray.init()
    
    # 创建 PaddleOCR Actor 池（4个实例）
    pool = PaddleOCRPool.remote(
        num_workers=4,
        device="gpu",  # 或 "cpu"
        paddlex_config="/inspire/hdd/project/video-understanding/public/personal/hzzeng/workspace/paddle_ocr/PaddleOCR.yaml",  # 可选
        # paddlex_home="/path/to/paddlex",  # 可选
    )
    
    print("PaddleOCR Actor Pool 已启动，包含 4 个实例")
    
    # 使用示例：
    # 1. 单张图片预测
    # result_ref = ray.get(pool.submit_predict.remote("path/to/image.jpg"))
    # result = ray.get(result_ref)
    
    # 2. 批量预测
    # image_paths = ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]
    # refs = ray.get(pool.map_predict.remote(image_paths))
    # results = ray.get(refs)  # 自己控制何时 get
    
    # 3. 批量推理（带保存）
    # refs = ray.get(pool.map_infer.remote(
    #     image_paths=image_paths,
    #     output_dir="./output",
    #     save_image=True,
    #     save_json=True
    # ))
    # results = ray.get(refs)  # 自己控制何时 get

