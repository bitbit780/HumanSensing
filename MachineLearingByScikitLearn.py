# ライブラリのインストール
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# データセットの準備
X, y = load_iris(return_X_y=True)

print("説明変数")
print(X[:10])

print("目的変数")
print(y[:120])

# 機械学習モデルの学習

clf = LogisticRegression(max_iter=120, random_state=0).fit(X,y)

# 機械学習モデルによる推論
r = clf.predict(X[40:80, :])
print("推論", r)
print("正解", y[40:80])

# 推論結果が各クラスに属する確率
proba = clf.predict_proba(X[40:80, :])
print(proba[0])