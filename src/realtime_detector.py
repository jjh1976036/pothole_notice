import cv2
import numpy as np
from ultralytics import YOLO
import torch
from pathlib import Path
import time
from collections import deque
import threading
import queue
import pyttsx3
from datetime import datetime

class PotholeDetector:
    def __init__(self, model_path, confidence_threshold=0.5):
        """
        실시간 포트홀 감지기
        
        Args:
            model_path: 학습된 YOLOv8 모델 경로
            confidence_threshold: 감지 신뢰도 임계값
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 경고 시스템 초기화
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)
        self.last_warning_time = 0
        self.warning_cooldown = 3  # 3초 쿨다운
        
        # 감지 이력 관리
        self.detection_history = deque(maxlen=30)  # 최근 30프레임 이력
        self.detection_log = []
        
        # 성능 모니터링
        self.fps_history = deque(maxlen=30)
        
    def calculate_danger_level(self, bbox, frame_shape):
        """
        포트홀의 위험도 계산
        
        Args:
            bbox: 감지된 바운딩 박스 [x1, y1, x2, y2]
            frame_shape: 프레임 크기 (height, width)
        """
        height, width = frame_shape[:2]
        
        # 바운딩 박스 크기 계산
        box_width = bbox[2] - bbox[0]
        box_height = bbox[3] - bbox[1]
        box_area = box_width * box_height
        frame_area = width * height
        
        # 상대 크기 (화면 대비 포트홀 크기)
        relative_size = box_area / frame_area
        
        # Y 위치 (화면 하단에 가까울수록 위험)
        y_center = (bbox[1] + bbox[3]) / 2
        proximity = y_center / height
        
        # 위험도 계산 (0-1 scale)
        danger_score = (relative_size * 0.4 + proximity * 0.6)
        
        # 위험 레벨 분류
        if danger_score > 0.3:
            return "HIGH", danger_score
        elif danger_score > 0.15:
            return "MEDIUM", danger_score
        else:
            return "LOW", danger_score
    
    def issue_warning(self, danger_level, num_potholes):
        """
        음성 경고 발생
        
        Args:
            danger_level: 위험도 레벨
            num_potholes: 감지된 포트홀 수
        """
        current_time = time.time()
        
        # 쿨다운 체크
        if current_time - self.last_warning_time < self.warning_cooldown:
            return
        
        # 위험도에 따른 경고 메시지
        if danger_level == "HIGH":
            message = f"경고! 전방 {num_potholes}개 포트홀 주의!"
        elif danger_level == "MEDIUM":
            message = f"주의! 포트홀 감지"
        else:
            return  # LOW 레벨은 경고 없음
        
        # 비동기 음성 출력
        threading.Thread(target=self._speak, args=(message,), daemon=True).start()
        self.last_warning_time = current_time
    
    def _speak(self, text):
        """TTS 음성 출력"""
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except:
            pass
    
    def draw_detections(self, frame, results):
        """
        감지 결과를 프레임에 그리기
        
        Args:
            frame: 원본 프레임
            results: YOLO 감지 결과
        """
        annotated_frame = frame.copy()
        height, width = frame.shape[:2]
        
        max_danger_level = "LOW"
        total_potholes = 0
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for box in boxes:
                # 신뢰도 필터링
                conf = box.conf[0].item()
                if conf < self.confidence_threshold:
                    continue
                
                # 바운딩 박스 좌표
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # 위험도 계산
                danger_level, danger_score = self.calculate_danger_level(
                    [x1, y1, x2, y2], frame.shape
                )
                
                # 색상 설정 (위험도에 따라)
                if danger_level == "HIGH":
                    color = (0, 0, 255)  # 빨강
                    max_danger_level = "HIGH"
                elif danger_level == "MEDIUM":
                    color = (0, 165, 255)  # 주황
                    if max_danger_level != "HIGH":
                        max_danger_level = "MEDIUM"
                else:
                    color = (0, 255, 0)  # 초록
                
                # 바운딩 박스 그리기
                cv2.rectangle(annotated_frame, 
                            (int(x1), int(y1)), 
                            (int(x2), int(y2)), 
                            color, 2)
                
                # 레이블 그리기
                label = f"Pothole {conf:.2f} [{danger_level}]"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                
                cv2.rectangle(annotated_frame,
                            (int(x1), int(y1) - label_size[1] - 10),
                            (int(x1) + label_size[0], int(y1)),
                            color, -1)
                
                cv2.putText(annotated_frame, label,
                          (int(x1), int(y1) - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                total_potholes += 1
                
                # 감지 로그 저장
                self.detection_log.append({
                    'timestamp': datetime.now().isoformat(),
                    'confidence': conf,
                    'danger_level': danger_level,
                    'bbox': [x1, y1, x2, y2]
                })
        
        # 경고 발생
        if total_potholes > 0:
            self.issue_warning(max_danger_level, total_potholes)
        
        # 상태 정보 오버레이
        self._draw_status_overlay(annotated_frame, total_potholes, max_danger_level)
        
        return annotated_frame, total_potholes
    
    def _draw_status_overlay(self, frame, num_detections, danger_level):
        """
        상태 정보 오버레이 그리기
        """
        height, width = frame.shape[:2]
        
        # 상단 상태바 배경
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 80), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # FPS 계산
        if len(self.fps_history) > 0:
            avg_fps = np.mean(self.fps_history)
        else:
            avg_fps = 0
        
        # 상태 정보 텍스트
        status_text = [
            f"FPS: {avg_fps:.1f}",
            f"Potholes: {num_detections}",
            f"Danger: {danger_level}",
            f"Device: {self.device.upper()}"
        ]
        
        # 텍스트 그리기
        y_offset = 25
        for i, text in enumerate(status_text):
            cv2.putText(frame, text,
                       (10, y_offset + i * 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 위험도 인디케이터
        if danger_level == "HIGH":
            cv2.rectangle(frame, (width - 150, 10), (width - 10, 70), (0, 0, 255), 3)
            cv2.putText(frame, "DANGER", (width - 140, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif danger_level == "MEDIUM":
            cv2.rectangle(frame, (width - 150, 10), (width - 10, 70), (0, 165, 255), 3)
            cv2.putText(frame, "CAUTION", (width - 140, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    
    def process_video(self, source, output_path=None, display=True):
        """
        비디오 처리 (파일 또는 웹캠)
        
        Args:
            source: 비디오 소스 (파일 경로 또는 웹캠 인덱스)
            output_path: 출력 비디오 저장 경로
            display: 화면 표시 여부
        """
        # 비디오 캡처 초기화
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video source {source}")
            return
        
        # 비디오 속성 가져오기
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video Info: {width}x{height} @ {fps}fps")
        
        # 출력 비디오 설정
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # 처리 루프
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_start_time = time.time()
                
                # YOLO 추론
                results = self.model(frame, 
                                    stream=True, 
                                    conf=self.confidence_threshold,
                                    device=self.device,
                                    verbose=False)
                
                # 감지 결과 처리
                results_list = list(results)
                annotated_frame, num_detections = self.draw_detections(frame, results_list)
                
                # FPS 계산
                frame_time = time.time() - frame_start_time
                current_fps = 1 / frame_time if frame_time > 0 else 0
                self.fps_history.append(current_fps)
                
                # 출력 비디오 저장
                if output_path:
                    out.write(annotated_frame)
                
                # 화면 표시
                if display:
                    cv2.imshow('Pothole Detection', annotated_frame)
                    
                    # ESC 키로 종료
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                
                frame_count += 1
                
                # 진행 상황 출력
                if frame_count % 30 == 0:
                    elapsed_time = time.time() - start_time
                    avg_fps = frame_count / elapsed_time
                    print(f"Processed {frame_count} frames, Avg FPS: {avg_fps:.2f}")
        
        finally:
            # 정리
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()
            
            # 최종 통계
            total_time = time.time() - start_time
            print(f"\nProcessing Complete:")
            print(f"Total Frames: {frame_count}")
            print(f"Total Time: {total_time:.2f}s")
            print(f"Average FPS: {frame_count/total_time:.2f}")
            print(f"Total Detections: {len(self.detection_log)}")
    
    def save_detection_log(self, output_path):
        """감지 로그 저장"""
        import json
        
        with open(output_path, 'w') as f:
            json.dump(self.detection_log, f, indent=2, ensure_ascii=False)
        
        print(f"Detection log saved to {output_path}")

def main():
    # 모델 경로 설정
    model_path = "pothole_detection/train/weights/best.pt"
    
    # 감지기 초기화
    detector = PotholeDetector(
        model_path=model_path,
        confidence_threshold=0.5
    )
    
    # 비디오 소스 선택
    # source = 0  # 웹캠
    source = "path/to/dashcam_video.mp4"  # 블랙박스 비디오 파일
    
    # 실시간 감지 실행
    output_video = "output/detection_result.mp4"
    detector.process_video(
        source=source,
        output_path=output_video,
        display=True
    )
    
    # 감지 로그 저장
    detector.save_detection_log("output/detection_log.json")

if __name__ == "__main__":
    main()