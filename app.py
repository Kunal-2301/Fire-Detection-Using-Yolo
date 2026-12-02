from flask import Flask, request, jsonify, render_template

from app.live import live
from app.predict import PredictionPipeline, to_jpeg
from app.utils import decodeImage, encodeImage

app = Flask(__name__)
app.register_blueprint(live)


class ClientApp:
    def __init__(self):
        self.filename = "inputImage.jpg"
        self.detector = PredictionPipeline(self.filename)


clApp = ClientApp()


@app.route("/", methods=['GET'])
def home():
    return render_template('index.html')


@app.route("/predict", methods=['POST'])
def predictRoute():
    try:
        image = request.json['image']
        decodeImage(image, clApp.filename)
        status, detections, annotated = clApp.detector.predict()
    except FileNotFoundError as e:  # model not trained yet
        return jsonify({"error": str(e)}), 503
    except (KeyError, TypeError, ValueError) as e:  # bad request
        return jsonify({"error": f"Invalid image: {e}"}), 400

    return jsonify({"status": status,
                    "detections": detections,
                    "annotated": encodeImage(to_jpeg(annotated))})


if __name__ == "__main__":
    # Only this computer can open the app.
    # Use host='0.0.0.0' to allow other devices on your network (there is no login).
    app.run(host='127.0.0.1', port=8080)
