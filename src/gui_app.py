import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from pathlib import Path
import json
from datetime import datetime
from realtime_detector import PotholeDetector

class VideoThread(QThread):
    changePixmap = pyqtSignal(QImage)
    updateStats = pyqtSignal(dict)
    
    def __init__(self, detector, source):
        super().__init__()
        self.detector = detector
        self.source = source
        self.is_running = True
        
    def run(self):
        cap = cv2.VideoCapture(self.source)
        
        while self.is_running:
            ret, frame = cap.read()
            if ret:
                # 포트홀 감지
                results = self.detector.model(frame, stream=True, 
                                             conf=self.detector.confidence_threshold,
                                             device=self.detector.device,
                                             verbose=False)
                
                results_list = list(results)
                annotated_frame, num_detections = self.detector.draw_detections(frame, results_list)
                
                # Qt 이미지로 변환
                rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                
                # 신호 발생
                self.changePixmap.emit(qt_image.scaled(960, 540, Qt.KeepAspectRatio))
                
                # 통계 업데이트
                stats = {
                    'detections': num_detections,
                    'total_logs': len(self.detector.detection_log),
                    'fps': np.mean(self.detector.fps_history) if len(self.detector.fps_history) > 0 else 0
                }
                self.updateStats.emit(stats)
        
        cap.release()
    
    def stop(self):
        self.is_running = False

class PotholeDetectorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.detector = None
        self.video_thread = None
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle('포트홀 감지 시스템')
        self.setGeometry(100, 100, 1200, 800)
        
        # 메인 위젯
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # 레이아웃
        layout = QVBoxLayout()
        main_widget.setLayout(layout)
        
        # 툴바 생성
        self.create_toolbar()
        
        # 비디오 디스플레이
        self.video_label = QLabel()
        self.video_label.setMinimumSize(960, 540)
        self.video_label.setStyleSheet("QLabel { background-color: black; }")
        self.video_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_label)
        
        # 컨트롤 패널
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel)
        
        # 상태바
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('준비')
        
        # 스타일 적용
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QPushButton {
                padding: 8px 15px;
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                padding-top: 10px;
            }
            QSlider::groove:horizontal {
                height: 8px;
                background: #d3d3d3;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #4CAF50;
                border: 1px solid #5c5c5c;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
        """)
    
    def create_toolbar(self):
        toolbar = self.addToolBar('Main')
        toolbar.setMovable(False)
        
        # 모델 로드
        load_model_action = QAction(QIcon(), '모델 로드', self)
        load_model_action.triggered.connect(self.load_model)
        toolbar.addAction(load_model_action)
        
        # 비디오 선택
        select_video_action = QAction(QIcon(), '비디오 선택', self)
        select_video_action.triggered.connect(self.select_video)
        toolbar.addAction(select_video_action)
        
        # 웹캠 사용
        webcam_action = QAction(QIcon(), '웹캠 사용', self)
        webcam_action.triggered.connect(self.use_webcam)
        toolbar.addAction(webcam_action)
        
        toolbar.addSeparator()
        
        # 시작/정지
        self.start_button = QAction(QIcon(), '감지 시작', self)
        self.start_button.triggered.connect(self.start_detection)
        self.start_button.setEnabled(False)
        toolbar.addAction(self.start_button)
        
        self.stop_button = QAction(QIcon(), '감지 정지', self)
        self.stop_button.triggered.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        toolbar.addAction(self.stop_button)
        
        toolbar.addSeparator()
        
        # 로그 저장
        save_log_action = QAction(QIcon(), '로그 저장', self)
        save_log_action.triggered.connect(self.save_log)
        toolbar.addAction(save_log_action)
        
        # 설정
        settings_action = QAction(QIcon(), '설정', self)
        settings_action.triggered.connect(self.open_settings)
        toolbar.addAction(settings_action)
    
    def create_control_panel(self):
        panel = QWidget()
        layout = QHBoxLayout()
        panel.setLayout(layout)
        
        # 통계 정보
        stats_group = QGroupBox("감지 통계")
        stats_layout = QGridLayout()
        stats_group.setLayout(stats_layout)
        
        self.fps_label = QLabel("FPS: 0.0")
        self.detection_label = QLabel("현재 감지: 0")
        self.total_label = QLabel("총 감지: 0")
        
        stats_layout.addWidget(self.fps_label, 0, 0)
        stats_layout.addWidget(self.detection_label, 0, 1)
        stats_layout.addWidget(self.total_label, 0, 2)
        
        layout.addWidget(stats_group)
        
        # 감지 설정
        settings_group = QGroupBox("감지 설정")
        settings_layout = QVBoxLayout()
        settings_group.setLayout(settings_layout)
        
        # 신뢰도 슬라이더
        confidence_layout = QHBoxLayout()
        confidence_layout.addWidget(QLabel("신뢰도:"))
        
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(1, 100)
        self.confidence_slider.setValue(50)
        self.confidence_slider.valueChanged.connect(self.update_confidence)
        confidence_layout.addWidget(self.confidence_slider)
        
        self.confidence_value = QLabel("0.50")
        confidence_layout.addWidget(self.confidence_value)
        
        settings_layout.addLayout(confidence_layout)
        
        # 경고 설정
        self.audio_warning = QCheckBox("음성 경고 활성화")
        self.audio_warning.setChecked(True)
        settings_layout.addWidget(self.audio_warning)
        
        layout.addWidget(settings_group)
        
        # 비디오 정보
        info_group = QGroupBox("비디오 정보")
        info_layout = QVBoxLayout()
        info_group.setLayout(info_layout)
        
        self.source_label = QLabel("소스: 없음")
        self.model_label = QLabel("모델: 없음")
        
        info_layout.addWidget(self.source_label)
        info_layout.addWidget(self.model_label)
        
        layout.addWidget(info_group)
        
        return panel
    
    def load_model(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "모델 선택", "", "Model Files (*.pt *.onnx)"
        )
        
        if file_path:
            try:
                self.detector = PotholeDetector(file_path, confidence_threshold=0.5)
                self.model_label.setText(f"모델: {Path(file_path).name}")
                self.status_bar.showMessage('모델 로드 완료')
                self.start_button.setEnabled(True)
                QMessageBox.information(self, "성공", "모델이 성공적으로 로드되었습니다.")
            except Exception as e:
                QMessageBox.critical(self, "오류", f"모델 로드 실패: {str(e)}")
    
    def select_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "비디오 선택", "", "Video Files (*.mp4 *.avi *.mov)"
        )
        
        if file_path:
            self.video_source = file_path
            self.source_label.setText(f"소스: {Path(file_path).name}")
            self.status_bar.showMessage('비디오 선택 완료')
    
    def use_webcam(self):
        self.video_source = 0
        self.source_label.setText("소스: 웹캠")
        self.status_bar.showMessage('웹캠 선택')
    
    def start_detection(self):
        if not hasattr(self, 'video_source'):
            QMessageBox.warning(self, "경고", "비디오 소스를 선택해주세요.")
            return
        
        if self.detector is None:
            QMessageBox.warning(self, "경고", "모델을 먼저 로드해주세요.")
            return
        
        # 비디오 스레드 시작
        self.video_thread = VideoThread(self.detector, self.video_source)
        self.video_thread.changePixmap.connect(self.update_image)
        self.video_thread.updateStats.connect(self.update_stats)
        self.video_thread.start()
        
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_bar.showMessage('감지 진행 중...')
    
    def stop_detection(self):
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread.wait()
            self.video_thread = None
        
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_bar.showMessage('감지 중지됨')
    
    def update_image(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image))
    
    def update_stats(self, stats):
        self.fps_label.setText(f"FPS: {stats['fps']:.1f}")
        self.detection_label.setText(f"현재 감지: {stats['detections']}")
        self.total_label.setText(f"총 감지: {stats['total_logs']}")
    
    def update_confidence(self, value):
        confidence = value / 100.0
        self.confidence_value.setText(f"{confidence:.2f}")
        
        if self.detector:
            self.detector.confidence_threshold = confidence
    
    def save_log(self):
        if self.detector and len(self.detector.detection_log) > 0:
            file_path, _ = QFileDialog.getSaveFileName(
                self, "로그 저장", f"detection_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", 
                "JSON Files (*.json)"
            )
            
            if file_path:
                self.detector.save_detection_log(file_path)
                QMessageBox.information(self, "성공", "로그가 저장되었습니다.")
        else:
            QMessageBox.warning(self, "경고", "저장할 로그가 없습니다.")
    
    def open_settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("설정")
        dialog.setModal(True)
        
        layout = QVBoxLayout()
        
        # 경고 쿨다운 설정
        cooldown_layout = QHBoxLayout()
        cooldown_layout.addWidget(QLabel("경고 쿨다운 (초):"))
        cooldown_spin = QSpinBox()
        cooldown_spin.setRange(1, 10)
        cooldown_spin.setValue(3)
        cooldown_layout.addWidget(cooldown_spin)
        layout.addLayout(cooldown_layout)
        
        # TTS 속도 설정
        tts_layout = QHBoxLayout()
        tts_layout.addWidget(QLabel("음성 속도:"))
        tts_slider = QSlider(Qt.Horizontal)
        tts_slider.setRange(100, 200)
        tts_slider.setValue(150)
        tts_layout.addWidget(tts_slider)
        layout.addLayout(tts_layout)
        
        # 버튼
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        
        dialog.setLayout(layout)
        dialog.exec_()
    
    def closeEvent(self, event):
        self.stop_detection()
        event.accept()

def main():
    app = QApplication(sys.argv)
    gui = PotholeDetectorGUI()
    gui.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()