#!/usr/bin/env python
"""
빠른 시작 스크립트
데이터 전처리부터 GUI 실행까지 자동으로 수행
"""

import os
import sys
import subprocess
from pathlib import Path

def check_requirements():
    """필수 패키지 확인 및 설치"""
    print("=" * 50)
    print("필수 패키지 확인 중...")
    print("=" * 50)
    
    try:
        import ultralytics
        import cv2
        import PyQt5
        print("✓ 모든 필수 패키지가 설치되어 있습니다.")
    except ImportError:
        print("필수 패키지를 설치합니다...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ 패키지 설치 완료")

def prepare_data():
    """데이터셋 준비"""
    print("\n" + "=" * 50)
    print("데이터셋 준비 중...")
    print("=" * 50)
    
    data_path = Path("data/yolo_dataset")
    if data_path.exists() and (data_path / "pothole.yaml").exists():
        print("✓ 데이터셋이 이미 준비되어 있습니다.")
        return True
    
    print("데이터 전처리를 시작합니다...")
    try:
        subprocess.run([sys.executable, "src/data_preprocessing.py"], check=True)
        print("✓ 데이터 전처리 완료")
        return True
    except subprocess.CalledProcessError:
        print("✗ 데이터 전처리 실패")
        return False

def check_model():
    """학습된 모델 확인"""
    print("\n" + "=" * 50)
    print("모델 확인 중...")
    print("=" * 50)
    
    model_path = Path("pothole_detection/train/weights/best.pt")
    if model_path.exists():
        print(f"✓ 학습된 모델 발견: {model_path}")
        return True
    
    print("학습된 모델이 없습니다.")
    response = input("모델을 학습하시겠습니까? (y/n): ")
    
    if response.lower() == 'y':
        print("모델 학습을 시작합니다. (시간이 오래 걸릴 수 있습니다)")
        try:
            subprocess.run([sys.executable, "src/train_model.py"], check=True)
            print("✓ 모델 학습 완료")
            return True
        except subprocess.CalledProcessError:
            print("✗ 모델 학습 실패")
            return False
    else:
        print("사전 학습된 YOLOv8 모델을 다운로드합니다...")
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')  # 기본 모델 다운로드
        print("✓ 기본 모델 다운로드 완료")
        print("  (포트홀 감지를 위해서는 학습이 필요합니다)")
        return False

def run_gui():
    """GUI 애플리케이션 실행"""
    print("\n" + "=" * 50)
    print("GUI 애플리케이션 실행")
    print("=" * 50)
    
    try:
        subprocess.run([sys.executable, "src/gui_app.py"])
    except KeyboardInterrupt:
        print("\n프로그램을 종료합니다.")
    except Exception as e:
        print(f"GUI 실행 오류: {e}")

def run_cli_demo():
    """CLI 데모 실행"""
    print("\n" + "=" * 50)
    print("CLI 데모 모드")
    print("=" * 50)
    
    print("사용 가능한 옵션:")
    print("1. 웹캠 실시간 감지")
    print("2. 비디오 파일 처리")
    print("3. 이미지 파일 테스트")
    
    choice = input("선택 (1-3): ")
    
    if choice == '1':
        print("웹캠을 시작합니다. ESC 키로 종료하세요.")
        subprocess.run([sys.executable, "-c", """
import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame)
    annotated = results[0].plot()
    
    cv2.imshow('Pothole Detection', annotated)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
        """])
    
    elif choice == '2':
        video_path = input("비디오 파일 경로: ")
        if Path(video_path).exists():
            print(f"비디오 처리 중: {video_path}")
            subprocess.run([sys.executable, "src/realtime_detector.py", 
                          "--source", video_path])
        else:
            print("파일을 찾을 수 없습니다.")
    
    elif choice == '3':
        print("이미지 테스트 기능은 준비 중입니다.")

def main():
    """메인 실행 함수"""
    print("=" * 50)
    print("포트홀 감지 시스템 - 빠른 시작")
    print("=" * 50)
    
    # 1. 패키지 확인
    check_requirements()
    
    # 2. 데이터 준비
    data_ready = prepare_data()
    
    # 3. 모델 확인
    model_ready = check_model()
    
    # 4. 실행 모드 선택
    print("\n" + "=" * 50)
    print("실행 모드 선택")
    print("=" * 50)
    print("1. GUI 모드 (권장)")
    print("2. CLI 데모 모드")
    print("3. 종료")
    
    choice = input("선택 (1-3): ")
    
    if choice == '1':
        run_gui()
    elif choice == '2':
        run_cli_demo()
    else:
        print("프로그램을 종료합니다.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n프로그램이 중단되었습니다.")
    except Exception as e:
        print(f"\n오류 발생: {e}")
        input("Enter 키를 눌러 종료하세요...")