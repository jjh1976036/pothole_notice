# 포트홀 감지 및 경고 시스템

블랙박스 영상에서 실시간으로 포트홀을 감지하고 운전자에게 경고하는 AI 기반 시스템입니다.

## 주요 기능

- **실시간 포트홀 감지**: YOLOv8 기반 고속 객체 감지
- **다단계 위험도 평가**: 포트홀 크기와 거리를 고려한 위험도 분석
- **음성 경고 시스템**: TTS를 통한 실시간 음성 경고
- **블랙박스 연동**: 비디오 파일 및 실시간 스트림 지원
- **GUI 인터페이스**: 사용자 친화적인 PyQt5 기반 인터페이스
- **감지 로그 저장**: JSON 형식으로 감지 이력 저장

## 설치 방법

### 1. 환경 설정

```bash
# Python 3.8 이상 필요
python --version

# 가상환경 생성 (권장)
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# 의존성 설치
pip install -r requirements.txt
```

### 2. 데이터셋 준비

```bash
# 데이터 전처리 실행
python src/data_preprocessing.py
```

이 스크립트는 다음 작업을 수행합니다:
- 압축된 데이터셋 해제
- COCO 형식을 YOLO 형식으로 변환
- 학습용 데이터셋 구조 생성

### 3. 모델 학습

```bash
# YOLOv8 모델 학습
python src/train_model.py
```

학습 옵션 조정:
- `model_name`: 'yolov8n.pt' (빠름), 'yolov8s.pt' (균형), 'yolov8m.pt' (정확)
- `epochs`: 학습 반복 횟수 (기본 100)
- `batch_size`: 배치 크기 (GPU 메모리에 따라 조정)

## 사용 방법

### GUI 애플리케이션 실행

```bash
python src/gui_app.py
```

1. **모델 로드**: 툴바에서 '모델 로드' 클릭 → 학습된 .pt 파일 선택
2. **비디오 소스 선택**: 
   - '비디오 선택': 블랙박스 영상 파일 선택
   - '웹캠 사용': 실시간 웹캠 사용
3. **감지 시작**: '감지 시작' 버튼 클릭
4. **설정 조정**:
   - 신뢰도 슬라이더: 감지 민감도 조정
   - 음성 경고: 체크박스로 활성화/비활성화

### 커맨드라인 실행

```bash
# 비디오 파일 처리
python src/realtime_detector.py --source "path/to/video.mp4" --output "output/result.mp4"

# 웹캠 실시간 처리
python src/realtime_detector.py --source 0
```

## 프로젝트 구조

```
pothole/
├── src/
│   ├── data_preprocessing.py    # 데이터 전처리
│   ├── train_model.py           # 모델 학습
│   ├── realtime_detector.py     # 실시간 감지 엔진
│   └── gui_app.py              # GUI 애플리케이션
├── data/
│   ├── extracted/              # 압축 해제된 원본 데이터
│   └── yolo_dataset/           # YOLO 형식 데이터셋
├── pothole_detection/          # 학습 결과 및 모델
├── output/                     # 출력 결과
├── requirements.txt            # 의존성 패키지
├── project_plan.md            # 프로젝트 계획서
└── README.md                  # 본 문서
```

## 성능 최적화 팁

### GPU 가속
- CUDA 지원 GPU 사용 시 자동으로 GPU 가속 활성화
- `nvidia-smi` 명령으로 GPU 사용률 모니터링

### 모델 최적화
- 실시간 처리: YOLOv8n (Nano) 모델 사용
- 높은 정확도: YOLOv8m (Medium) 또는 YOLOv8l (Large) 모델 사용
- ONNX 형식으로 export하여 추론 속도 향상 가능

### 메모리 관리
- 배치 크기 조정으로 메모리 사용량 제어
- 비디오 해상도 조정으로 처리 속도 향상

## 블랙박스 연동 방법

### USB 연결
1. 블랙박스를 USB로 PC에 연결
2. 블랙박스 저장 폴더 확인 (보통 `DCIM` 또는 `VIDEO`)
3. GUI에서 해당 비디오 파일 선택

### Wi-Fi 연결 (지원 모델)
1. 블랙박스 Wi-Fi 활성화
2. PC에서 블랙박스 Wi-Fi 연결
3. 스트림 URL을 비디오 소스로 입력

### 실시간 스트림
```python
# RTSP 스트림 예시
source = "rtsp://192.168.1.100:554/stream"
```

## 문제 해결

### CUDA 관련 오류
```bash
# PyTorch CUDA 버전 재설치
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 메모리 부족
- 배치 크기 감소: `batch_size=8` 또는 더 작게
- 이미지 크기 감소: `imgsz=416` 사용
- CPU 모드 사용: GPU 메모리 부족 시

### 음성 경고 작동 안 함
```bash
# Windows TTS 엔진 확인
pip install --upgrade pyttsx3
```

## 라이선스 및 데이터셋 정보

- 데이터셋: 도로장애물·표면 인지 영상(수도권)
- 모델: Ultralytics YOLOv8 (AGPL-3.0 라이선스)
- 개발: 포트홀 감지 프로젝트

## 향후 개선 사항

- [ ] GPS 좌표 연동으로 포트홀 위치 매핑
- [ ] 클라우드 서버 연동으로 포트홀 정보 공유
- [ ] 스마트폰 앱 개발
- [ ] 야간/우천 시 감지 성능 향상
- [ ] Edge 디바이스 배포 (Jetson Nano 등)