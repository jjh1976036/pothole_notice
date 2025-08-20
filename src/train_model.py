from ultralytics import YOLO
import torch
from pathlib import Path
import yaml

class PotholeDetectorTrainer:
    def __init__(self, data_yaml_path, model_name='yolov8n.pt'):
        """
        포트홀 감지 모델 학습 클래스
        
        Args:
            data_yaml_path: 데이터셋 설정 YAML 파일 경로
            model_name: 사용할 YOLOv8 모델 (n, s, m, l, x)
        """
        self.data_yaml_path = Path(data_yaml_path)
        self.model_name = model_name
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    def train(self, epochs=100, imgsz=640, batch_size=16):
        """
        YOLOv8 모델 학습
        
        Args:
            epochs: 학습 에폭 수
            imgsz: 입력 이미지 크기
            batch_size: 배치 크기
        """
        print(f"학습 시작 - Device: {self.device}")
        
        # YOLOv8 모델 로드
        model = YOLO(self.model_name)
        
        # 학습 파라미터 설정
        results = model.train(
            data=str(self.data_yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=self.device,
            project='pothole_detection',
            name='train',
            patience=20,
            save=True,
            save_period=10,
            cache=True,
            amp=True,  # Mixed precision training
            mosaic=1.0,  # Mosaic augmentation
            mixup=0.5,  # Mixup augmentation
            copy_paste=0.3,  # Copy-paste augmentation
            degrees=10,  # 회전 augmentation
            translate=0.1,  # 이동 augmentation
            scale=0.5,  # 스케일 augmentation
            shear=2.0,  # Shear augmentation
            perspective=0.0001,  # Perspective augmentation
            flipud=0.5,  # 상하 flip
            fliplr=0.5,  # 좌우 flip
            hsv_h=0.015,  # HSV hue augmentation
            hsv_s=0.7,  # HSV saturation augmentation
            hsv_v=0.4,  # HSV value augmentation
            cls=0.5,  # Classification loss weight
            box=7.5,  # Box loss weight
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            label_smoothing=0.0,
            nms_time_limit=10.0,
            exist_ok=True,
            pretrained=True,
            verbose=True
        )
        
        print("학습 완료!")
        return results
    
    def validate(self, model_path):
        """
        학습된 모델 검증
        
        Args:
            model_path: 학습된 모델 경로
        """
        model = YOLO(model_path)
        
        # Validation 수행
        metrics = model.val(
            data=str(self.data_yaml_path),
            imgsz=640,
            batch=16,
            device=self.device,
            split='val',
            save_json=True,
            save_hybrid=True,
            conf=0.25,
            iou=0.45,
            max_det=100,
            verbose=True
        )
        
        print(f"Validation Results:")
        print(f"mAP50: {metrics.box.map50:.4f}")
        print(f"mAP50-95: {metrics.box.map:.4f}")
        print(f"Precision: {metrics.box.p:.4f}")
        print(f"Recall: {metrics.box.r:.4f}")
        
        return metrics
    
    def export_model(self, model_path, format='onnx'):
        """
        모델을 다양한 형식으로 export
        
        Args:
            model_path: 학습된 모델 경로
            format: export 형식 (onnx, torchscript, coreml, etc.)
        """
        model = YOLO(model_path)
        
        # Export 수행
        path = model.export(
            format=format,
            imgsz=640,
            keras=False,
            optimize=True,
            half=False,
            int8=False,
            dynamic=True,
            simplify=True,
            opset=12,
            workspace=4,
            nms=False,
            batch=1
        )
        
        print(f"모델 export 완료: {path}")
        return path

def main():
    # 데이터셋 경로 설정
    data_yaml = Path(r"C:\Users\User\pothole\data\yolo_dataset\pothole.yaml")
    
    # 학습기 초기화
    trainer = PotholeDetectorTrainer(
        data_yaml_path=data_yaml,
        model_name='yolov8n.pt'  # nano 모델 (빠른 속도)
        # model_name='yolov8s.pt'  # small 모델 (균형)
        # model_name='yolov8m.pt'  # medium 모델 (높은 정확도)
    )
    
    # 모델 학습
    print("=" * 50)
    print("포트홀 감지 모델 학습 시작")
    print("=" * 50)
    
    results = trainer.train(
        epochs=100,
        imgsz=640,
        batch_size=16
    )
    
    # 모델 검증
    best_model_path = "pothole_detection/train/weights/best.pt"
    if Path(best_model_path).exists():
        print("\n" + "=" * 50)
        print("모델 검증")
        print("=" * 50)
        trainer.validate(best_model_path)
        
        # 모델 export (옵션)
        print("\n" + "=" * 50)
        print("모델 Export")
        print("=" * 50)
        trainer.export_model(best_model_path, format='onnx')

if __name__ == "__main__":
    main()