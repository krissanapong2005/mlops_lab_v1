# train.py
import pickle
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def main():
    # 1) โหลดข้อมูล
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = iris.target_names.tolist()  # ['setosa', 'versicolor', 'virginica']

    # 2) แบ่ง train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) สร้าง Pipeline (Scaler + LogisticRegression)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=None))
    ])

    # 4) เทรน
    pipe.fit(X_train, y_train)

    # 5) ประเมิน
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")

    # 6) เซฟเป็นไฟล์ pkl (รวม target_names ไปด้วย)
    out = {
        "model": pipe,
        "target_names": target_names
    }
    with open("iris_model.pkl", "wb") as f:
        pickle.dump(out, f)
    print("Saved model to iris_model.pkl")

if __name__ == "__main__":
    main()
