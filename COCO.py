#ライブラリのインストール

import colorsys
import os
import random
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageFont
from pydantic import BaseModel
from ultralytics import YOLO

# 画像の準備

# 画像が保存されているディレクトリのパス
img_dir = "D:\\111.Study\\056.HumanSensing\\content"

# 処理対象の画像ファイル名
# img_filename = "tonyminguillon-child-6276604_1280.jpg"
img_filename = "suitcase-1412996_1920.jpg"
img_path = os.path.join(
    img_dir, img_filename
) # ディレクトリパスとファイル名を統合して完全なファイルパスを作成

img = cv2.imread(img_path) # OpenCVを使用して画像を読み込む

# Matplotlibを使用して画像を表示
# plt.imshow(img[:,:,::-1])
# plt.show()

# 物体検出モデルの準備
model = YOLO("yolov8m.pt")

# クラス一覧
classnames = model.names
print("クラスの数", len(classnames))
print(classnames)

# 推論
# predict()メソッドは画像内の物体を検出し、その結果をリストで返す
results = model.predict(img)

# plot()メソッドは検出結果をもとの画像上に描画した新しい画像を返す
result_plot = results[0].plot()

# 生成されたかしか結果を表示
plt.imshow(result_plot[:,:,::-1])
plt.show()


# ラベルごとの信頼度スコア
INDEX = 0

print("ラベルID: ", results[0].boxes.cls.cpu().numpy().astype(int)[INDEX])
print("信頼度スコア: ", results[0].boxes.conf.cpu().numpy()[INDEX])
print("検出矩形の座標: ", results[0].boxes.xyxy.cpu().numpy()[INDEX])

# conf=0.01

results_ = model.predict(img, conf=0.8)

result_plot = results_[0].plot()
plt.imshow(result_plot[:,:,::-1])
plt.show()
