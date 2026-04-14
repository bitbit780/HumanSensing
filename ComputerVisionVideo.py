# ライブラリのインポート

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# 動画ファイルのパスの指定
test_mv = "D:\\111.Study\\056.HumanSensing\\content\\6387-191695740_medium.mp4"

# 動画データの読み込み
cap = cv2.VideoCapture(test_mv)

# 動画データのプロパティを取得

# # 幅
# w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
# print(f"幅: {w}")
# # 高さ
# h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
# print(f"高さ: {h}")

# # 総フレーム数
# count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
# print(f"フレーム数: {count}")

# # fps
fps = cap.get(cv2.CAP_PROP_FPS)
# print(f"FPS: {fps}")

# # 秒数
# sec = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
# print (f"時間: {sec}sec")

# # コーデックの取得
# fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
# print(f'コーデック: {"".join([chr((fourcc_int >> 8* i) & 0xFF) for i in range(4)])}')

# 特定のフレームの抽出
target_frame = 30 # 抽出したいフレームのインデックス（番号）
cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
# 任意のフレームを指定
ret, frame = cap.read()

# plt.imshow(frame[:, :, ::-1])
# plt.show()

START_TIME = 0.4
END_TIME = 3.4
FREQ_TIME = 0.2

freq_frame = int(fps*FREQ_TIME)

# 動画書き出し設定
output_movie_path = "output.mp4"
frame_rate = freq_frame # フレームレート
size = (640, 480) # 動画の画面サイズ
fmt = cv2.VideoWriter_fourcc("m", "p", "4", "v")
# コーデック
font = cv2.FONT_HERSHEY_DUPLEX
writer = cv2.VideoWriter(output_movie_path, fmt, frame_rate, size) # ライター作成

if not writer.isOpened():
    print("can't be opend")

# リサイズおよび書き出し
for i in tqdm(range(int(fps*START_TIME), int(fps*END_TIME))):
    if i % freq_frame == 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break
        # 画像処理
        frame = cv2.resize(frame, (640, 480))
        cv2.putText(frame, f"frame: {str(i)}", (50, 50), font, 1, (0, 0, 255), 2, cv2.LINE_AA)

        writer.write(frame) # 書き込み
writer.release() # ファイルを閉じる