import pandas as pd
import tensorflow as tf
import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load dataset
data = pd.read_csv("spam.csv")

# Convert labels to numbers
data["label"] = data["label"].map({"ham":0, "spam":1})

texts = data["text"].values
labels = data["label"].values

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2)

# Tokenize
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=20)
X_test_pad = pad_sequences(X_test_seq, maxlen=20)

# Build model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(5000, 32, input_length=20),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])

# Train
model.fit(X_train_pad, y_train, epochs=10, validation_data=(X_test_pad, y_test))

# Test prediction
sample = ["Congratulations! You won free money"]
sample_seq = tokenizer.texts_to_sequences(sample)
sample_pad = pad_sequences(sample_seq, maxlen=20)

pred = model.predict(sample_pad)[0][0]
print("Spam" if pred > 0.5 else "Not Spam")

model.save("spam_model.h5")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Model & Tokenizer saved ✔")