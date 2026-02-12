from flask import Flask, render_template, request
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model & tokenizer
model = tf.keras.models.load_model("spam_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        text = request.form["message"]

        seq = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=20)

        pred = model.predict(padded)[0][0]
        prediction = "Spam" if pred > 0.5 else "Not Spam"

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
