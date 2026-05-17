基于Perclos＆改进YOLOv7的驾驶员疲劳驾驶DMS检测系统（哈欠＆喝水＆抽烟＆打电话检测）
疲劳监测系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b5a57cef153c45cebf4944271d60d58f.png)
疲劳驾驶司机异常驾驶行为检测及预警系统

1.基于深度学习的驾驶员分心驾驶行为 （疲劳＋危险行为）预
警系统，使用改进网络结构YOLOV7+PERCLOS实现。
2.可以检测是否存在玩手机、抽烟、喝水这三种行为，可以通
过计算眼睛和嘴巴的开合程度来判断是存在否闭眼或者打哈
欠，并计算疲劳程度

3.包括疲劳检测（打哈欠，低头，闭眼），吸烟检测，吃喝东
西检测，打电话检测，摄像头实时检测，视频导入检测。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fcb26916aef24894aa9f6dfdb351404f.png)

.python疲劳驾驶预警系统

基于Perclos和改进YOLOv7的驾驶员疲劳驾驶DMS（Driver Monitoring System）检测系统是一个复杂的任务，涉及多个步骤。
安装依赖、准备数据集、配置YOLO模型、训练评估以及构建GUI应用程序等方面进行
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f24210e9b3b7418391245d8489e6ad50.png)

### 1. 安装依赖

首先确保你的环境中已经安装了必要的库：

```bash
pip install torch torchvision torchaudio opencv-python ultralytics PyQt5 numpy pandas matplotlib scikit-learn
```
使用YOLOv7，请确保下载其官方实现并按照其文档进行操作。

### 2. 数据集准备

假设你已经有了一个包含标注的图像数据集，用于检测哈欠、喝水、抽烟、打电话等行为。这些图像应包括对应的标签文件（如YOLO格式）。组织数据集如下：

```
dms_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

创建`data.yaml`文件来定义数据集路径和类别信息：

```yaml
train: ./dms_dataset/images/train/
val: ./dms_dataset/images/val/

nc: 4  # 类别数量
names: ['yawning', 'drinking', 'smoking', 'calling']
```

### 3. 配置YOLOv8

加载YOLOv8模型，并准备好用于训练的数据集：

```python
from ultralytics import YOLO

# 加载预训练的YOLOv8n模型
model = YOLO('yolov8n.yaml')  # 或者 'yolov8n.pt' 如果你想从预训练权重开始
```

### 4. 训练模型

使用定义好的`data.yaml`文件开始训练：

```python
# 开始训练
results = model.train(data='path/to/data.yaml', epochs=100, imgsz=640, batch=16)
```

### 5. 评估模型

训练完成后，在验证集上评估模型性能：

```python
# 在验证集上评估模型性能
metrics = model.val()
print(f"Validation mAP: {metrics.box.map}")
```

### 6. 构建GUI应用程序

接下来，我们将构建一个简单的PyQt5 GUI应用程序来展示YOLOv8的检测结果。

```python
import sys
from PyQt5.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget, QPushButton, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
import cv2
import numpy as np
from ultralytics import YOLO

class AppDemo(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Driver Monitoring System')
        self.setGeometry(100, 100, 800, 600)

        self.image_label = QLabel(self)
        self.button = QPushButton("Load Image", self)
        self.button.clicked.connect(self.load_image)

        vbox = QVBoxLayout()
        vbox.addWidget(self.image_label)
        vbox.addWidget(self.button)
        self.setLayout(vbox)

        self.model = YOLO('path/to/your/best.pt')  # 使用训练好的模型

    def load_image(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Open file', '', "Image files (*.jpg *.png)")
        if fname:
            self.show_image(fname)

    def show_image(self, image_path):
        results = self.model.predict(source=image_path)
        img = cv2.imread(image_path)
        for r in results:
            for box in r.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绘制边界框
                
                label = r.names[int(r.boxes.cls[0])]  # 获取类别名称
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)  # 显示类别标签
        
        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.image_label.setPixmap(pixmap)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    demo = AppDemo()
    demo.show()
    sys.exit(app.exec_())
```

### 7. PERCLOS集成

PERCLOS（Percentage of Eye Closure Over the Pupil Over Time）是一种用于评估驾驶员警觉性的方法。需要额外的面部特征点检测（例如使用Dlib或MediaPipe），以计算眼睛闭合的比例。

下面呢，展示了如何在Python中使用MediaPipe Face Mesh来检测眼睛的状态：

```python
import mediapipe as mp
mp_face_mesh = mp.solutions.face_mesh

def calculate_perclos(face_landmarks):
    left_eye = [face_landmarks.landmark[i] for i in range(33, 42)]
    right_eye = [face_landmarks.landmark[i] for i in range(42, 48)]
    
    # 简单地通过比较眼睑的位置来判断眼睛是否闭合
    left_eye_closed = all([l.y > l_prev.y for l, l_prev in zip(left_eye[1:], left_eye[:-1])])
    right_eye_closed = all([r.y > r_prev.y for r, r_prev in zip(right_eye[1:], right_eye[:-1])])
    
    return (left_eye_closed or right_eye_closed)

with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as face_mesh:
    image = cv2.imread('path_to_image.jpg')
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if results.multi_face_landmarks:
        perclos = calculate_perclos(results.multi_face_landmarks[0])
        print(f"PERCLOS: {perclos}")
```

应用PERCLOS的计算会更加复杂，并且可能需要对视频流进行处理而不是单张图片。


```

### 5. PERCLOS集成

为了计算PERCLOS，我们需要使用Dlib来获取面部特征点。以下是一个简单的例子展示如何计算PERCLOS：

```python
import dlib
import cv2

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eyep[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        leftEye = [(shape.part(i).x, shape.part(i).y) for i in range(36, 42)]
        rightEye = [(shape.part(i).x, shape.part(i).y) for i in range(42, 48)]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        if ear < 0.25:  # 眼睛闭合阈值
            print("Driver is drowsy")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 8. 构建GUI应用程序

使用PySide2构建一个简单的UI来展示实时检测结果。以下是一个基本的例子：

```python
from PySide2.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget, QPushButton
from PySide2.QtGui import QPixmap, QImage
import sys
import cv2
import numpy as np
from ultralytics import YOLO  # 注意：此处应替换为YOLOv7的实际导入方式

class AppDemo(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Driver Monitoring System')
        self.setGeometry(100, 100, 800, 600)

        self.image_label = QLabel(self)
        self.button = QPushButton("Start Detection", self)
        self.button.clicked.connect(self.start_detection)

        vbox = QVBoxLayout()
        vbox.addWidget(self.image_label)
        vbox.addWidget(self.button)
        self.setLayout(vbox)

        self.model = YOLO('path/to/your/best.pt')  # 使用训练好的模型

    def start_detection(self):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            results = self.model.predict(source=frame)
            for r in results:
                for box in r.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    label = r.names[int(r.boxes.cls[0])]
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            height, width, channel = frame.shape
            bytes_per_line = 3 * width
            q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(q_img)
            self.image_label.setPixmap(pixmap)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    demo = AppDemo()
    demo.show()
    sys.exit(app.exec_())
```

### 9. 整合PERCLOS与YOLOv7检测

在上述UI中加入PERCLOS计算逻辑，可以在每次处理帧时调用PERCLOS函数并更新界面显示。



