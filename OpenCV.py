import sys, os
sys.path.append(os.pardir)  # 親ディレクトリのファイルをインポートするための設定
import cv2
import matplotlib.pyplot as plt
import numpy as np

test_pic = "D:\\111.Study\\056.HumanSensing\\content\\suitcase-1412996_1920.jpg"
# test_pic = "content/suitcase-1412996_1920.jpg"


# 画像データの読み込み
img = cv2.imread(test_pic)

if img is None:
    print("画像が読み込めませんでした。パスを確認してください。")
else:
    print("画像サイズ:", img.shape)

# plt.imshow(img[:, :, ::-1])
# plt.show()

# # 画像データの形状を取得
# h = img.shape[0]
# print(f"高さ: {h}")
# w = img.shape[1]
# print(f"幅: {w}")

# shape = img.shape
# print(f"画像の形状: {shape}")
# size = img.size
# print(f"合計画素数: {size}")
# dtype = img.dtype
# print(f"データ型: {dtype}")

# 画像データのコピー
annotated_img = img.copy() # 元のimgに影響しないようにコピー

# 矩形の書き込み

left_top = (875, 875)
right_bottom = (1025, 1050)

cv2.rectangle(annotated_img, left_top, right_bottom, (0, 255, 0), 3)
# plt.imshow(annotated_img[:, :, ::-1])
# plt.show()

cv2.circle(annotated_img, left_top, 10, (0, 0, 255), -1)
cv2.circle(annotated_img, right_bottom, 10, (255, 0, 0), -1)
plt.imshow(annotated_img[:, :, ::-1])
plt.show()