import json
import os
import zipfile
from pathlib import Path
import shutil
from tqdm import tqdm

class COCOtoYOLOConverter:
    def __init__(self, dataset_path, output_path):
        self.dataset_path = Path(dataset_path)
        self.output_path = Path(output_path)
        self.pothole_category_ids = [8, 9]  # 8: Pothole, 9: Filled pothole
        
    def extract_dataset(self):
        """데이터셋 압축 해제"""
        print("데이터셋 압축 해제 중...")
        
        for split in ['Training', 'Validation']:
            split_path = self.dataset_path / split
            
            # Annotations 압축 해제
            ann_path = split_path / 'Annotations' / 'TOA'
            for zip_file in ann_path.glob('*.zip'):
                extract_path = self.output_path / 'extracted' / split / 'annotations' / zip_file.stem
                extract_path.mkdir(parents=True, exist_ok=True)
                
                with zipfile.ZipFile(str(zip_file), 'r') as zip_ref:
                    zip_ref.extractall(str(extract_path))
            
            # Images 압축 해제
            img_path = split_path / 'Images' / 'TOA'
            for zip_file in img_path.glob('*.zip'):
                extract_path = self.output_path / 'extracted' / split / 'images' / zip_file.stem
                extract_path.mkdir(parents=True, exist_ok=True)
                
                with zipfile.ZipFile(str(zip_file), 'r') as zip_ref:
                    zip_ref.extractall(str(extract_path))
    
    def convert_bbox_coco_to_yolo(self, bbox, img_width, img_height):
        """COCO bbox를 YOLO 형식으로 변환"""
        x, y, width, height = bbox
        
        # 중심점 계산
        x_center = (x + width / 2) / img_width
        y_center = (y + height / 2) / img_height
        
        # 정규화된 너비와 높이
        norm_width = width / img_width
        norm_height = height / img_height
        
        return x_center, y_center, norm_width, norm_height
    
    def process_annotations(self):
        """COCO 어노테이션을 YOLO 형식으로 변환"""
        print("어노테이션 변환 중...")
        
        yolo_dataset = self.output_path / 'yolo_dataset'
        yolo_dataset.mkdir(exist_ok=True)
        
        for split in ['Training', 'Validation']:
            yolo_split = 'train' if split == 'Training' else 'val'
            
            # YOLO 디렉토리 생성
            (yolo_dataset / yolo_split / 'images').mkdir(parents=True, exist_ok=True)
            (yolo_dataset / yolo_split / 'labels').mkdir(parents=True, exist_ok=True)
            
            extracted_path = self.output_path / 'extracted' / split
            ann_dirs = list((extracted_path / 'annotations').glob('*'))
            
            for ann_dir in tqdm(ann_dirs, desc=f"Processing {split}"):
                for json_file in ann_dir.glob('*.json'):
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # 이미지 정보
                    img_info = data['images']
                    img_width = img_info['width']
                    img_height = img_info['height']
                    img_filename = img_info['file_name']
                    
                    # 해당 이미지 찾기
                    img_stem = img_filename.replace('.png', '')
                    img_found = False
                    
                    for img_dir in (extracted_path / 'images').glob('*'):
                        img_path = img_dir / img_filename
                        if img_path.exists():
                            # 이미지 복사
                            dst_img = yolo_dataset / yolo_split / 'images' / img_filename
                            shutil.copy2(img_path, dst_img)
                            img_found = True
                            break
                    
                    if not img_found:
                        continue
                    
                    # YOLO 라벨 파일 생성
                    label_file = yolo_dataset / yolo_split / 'labels' / f"{img_stem}.txt"
                    
                    with open(label_file, 'w') as f:
                        for ann in data['annotations']:
                            if ann['category_id'] in self.pothole_category_ids:
                                # 포트홀 클래스는 0으로 통일
                                class_id = 0
                                
                                # COCO bbox를 YOLO 형식으로 변환
                                yolo_bbox = self.convert_bbox_coco_to_yolo(
                                    ann['bbox'], img_width, img_height
                                )
                                
                                # YOLO 형식으로 저장
                                f.write(f"{class_id} {' '.join(map(str, yolo_bbox))}\n")
    
    def create_yaml_config(self):
        """YOLO 학습을 위한 YAML 설정 파일 생성"""
        yaml_content = f"""# Pothole Detection Dataset
path: {self.output_path / 'yolo_dataset'}
train: train/images
val: val/images

# Classes
nc: 1  # number of classes
names: ['pothole']  # class names
"""
        
        yaml_path = self.output_path / 'yolo_dataset' / 'pothole.yaml'
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        
        print(f"YAML 설정 파일 생성: {yaml_path}")
    
    def run(self):
        """전체 변환 프로세스 실행"""
        print("데이터 전처리 시작...")
        self.extract_dataset()
        self.process_annotations()
        self.create_yaml_config()
        print("데이터 전처리 완료!")

if __name__ == "__main__":
    dataset_path = r"C:\Users\User\Downloads\도로장애물·표면 인지 영상(수도권)"
    output_path = r"C:\Users\User\pothole\data"
    
    converter = COCOtoYOLOConverter(dataset_path, output_path)
    converter.run()