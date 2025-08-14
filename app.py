# app.py
import numpy as np
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

# โหลดโมเดลที่บันทึกไว้
try:
    with open('iris_model.pkl', 'rb') as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    iris_target_names = bundle["target_names"]  # ['setosa','versicolor','virginica']
except FileNotFoundError:
    model = None
    iris_target_names = None
    print("Error: ไม่พบไฟล์ 'iris_model.pkl' กรุณารัน train.py ก่อน")

def to_2d_features(x):
    arr = np.array(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 4:
        raise ValueError("features ต้องยาว 4 ค่า: [sepal_len, sepal_wid, petal_len, petal_wid]")
    return arr

@app.route('/', methods=['GET'])
def index():
    return "<h1>Iris Prediction API</h1><p>POST /predict ด้วย JSON {'features':[5.1,3.5,1.4,0.2]}</p>"

# ตัวอย่าง POST: {"features":[5.1,3.5,1.4,0.2]}
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. กรุณารัน train.py เพื่อสร้าง iris_model.pkl"}), 500

    try:
        data = request.get_json(force=True)
        if "features" not in data:
            return jsonify({"error": "ต้องส่งคีย์ 'features' ใน JSON"}), 400

        features = to_2d_features(data["features"])
        pred_idx = int(model.predict(features)[0])
        pred_name = iris_target_names[pred_idx]

        return jsonify({
            "input_features": data["features"],
            "predicted_index": pred_idx,
            "predicted_class": pred_name
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    # app.run(debug=True)  # ใช้ตอนพัฒนา
    app.run(host='0.0.0.0', port=5001)  # ใช้จริง/ให้เครื่องอื่นเรียกได้
