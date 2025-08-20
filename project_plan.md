# 포트홀 감지 및 경고 시스템 프로젝트

## 프로젝트 개요
블랙박스 영상에서 실시간으로 포트홀을 감지하고 운전자에게 경고하는 시스템

## 데이터셋 정보
- **위치**: `C:\Users\User\Downloads\도로장애물·표면 인지 영상(수도권)`
- **구조**: COCO 형식의 JSON 어노테이션
- **카테고리**: 
  - TOA (도로 장애물): 포트홀(category_id: 8), 메운 포트홀(9) 등
  - CRACK (도로 균열)

## 시스템 아키텍처

### 1. 핵심 컴포넌트
- **Object Detection Model**: YOLOv8 (실시간 처리에 적합)
- **Video Input Module**: 블랙박스 영상 스트림 처리
- **Warning System**: 시각적/음성 경고
- **Data Logger**: 감지된 포트홀 위치 및 시간 기록

### 2. 기술 스택
- **Deep Learning**: PyTorch, Ultralytics YOLOv8
- **Video Processing**: OpenCV
- **UI**: Tkinter 또는 PyQt5
- **Audio Alert**: pyttsx3 (TTS)
- **GPS Integration**: gpsd (옵션)

### 3. 파이프라인
1. 블랙박스 영상 입력 (실시간/파일)
2. 프레임 추출 및 전처리
3. YOLOv8 모델로 포트홀 감지
4. 감지 시 경고 발생
5. 결과 로깅 및 시각화

## 주요 기능
1. **실시간 감지**: 30+ FPS 처리 목표
2. **다중 경고 레벨**: 포트홀 크기/거리에 따른 단계별 경고
3. **야간 모드**: 저조도 환경 대응
4. **기록 기능**: 감지 이력 저장 및 리포트 생성
5. **블랙박스 연동**: USB/Wi-Fi 연결 지원

## 개발 단계
1. 데이터 전처리 및 변환 (COCO → YOLO 형식)
2. YOLOv8 모델 학습
3. 실시간 추론 엔진 구현
4. 경고 시스템 개발
5. UI 및 블랙박스 연동
6. 성능 최적화 및 테스트