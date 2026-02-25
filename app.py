from flask import Flask, render_template, request, make_response
from ultralytics import YOLO
import os
from datetime import datetime

app = Flask(__name__)

model = YOLO("runs/detect/train/weights/best.pt")

calorie_map = {
    "egg": 72,
    "banana": 105,
    "rice": 130,
    "bread": 66,
    "jalebi": 150
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/download", methods=["GET"])
def download():
    food = request.args.get("food", "")
    quantity = request.args.get("quantity", "")
    unit = request.args.get("unit", "")
    calories = request.args.get("calories", "")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"calorie_result_{timestamp}.txt"

    content = (
        "Food Calorie Estimator نتيجه\n"
        "---------------------------\n"
        f"Food: {food}\n"
        f"Quantity: {quantity} {unit}\n"
        f"Calories: {calories} kcal\n"
    )

    resp = make_response(content)
    resp.headers["Content-Type"] = "text/plain; charset=utf-8"
    resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return resp

@app.route("/predict", methods=["POST"])
def predict():
    image = request.files["image"]
    quantity = int(request.form["quantity"])
    unit = request.form.get("unit", "pieces")

    img_path = "temp.jpg"
    image.save(img_path)

    try:
        results = model(img_path)
        r0 = results[0] if results else None

        if r0 is None or r0.boxes is None or len(r0.boxes) == 0:
            return render_template(
                "index.html",
                error="No food detected in the image. Please try a clearer photo.",
            )

        boxes = r0.boxes
        # If multiple detections exist, use the highest-confidence one.
        best_idx = int(boxes.conf.argmax().item()) if boxes.conf is not None else 0
        class_id = int(boxes.cls[best_idx].item())
        food = r0.names[class_id]

        food_key = str(food).lower()
        base = calorie_map.get(food_key, 0)
        # Assumption: calorie_map values are "per piece" when unit=pieces,
        # and "per 100g" when unit=grams.
        if unit == "grams":
            calories = base * (quantity / 100.0)
        else:
            unit = "pieces"
            calories = base * quantity

        return render_template(
            "index.html",
            food=food,
            quantity=quantity,
            unit=unit,
            calories=calories,
        )
    finally:
        if os.path.exists(img_path):
            os.remove(img_path)

if __name__ == "__main__":
    app.run(debug=True)
