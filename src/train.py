import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import time 
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.dummy import DummyClassifier
import matplotlib.pyplot as plt
import os
import sys
sys.stdout.reconfigure(encoding="utf-8")

df = pd.read_csv("data/processed/cleaned_reviews.csv").fillna("")

X = df["review"].to_numpy(dtype=object)
y = df["sentiment"].map({"positive": 1, "negative": 0}).to_numpy(dtype=int)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
print("veri bölümü: ", df.shape, X_train.shape, X_val.shape, X_test.shape)
vectorizer = tf.keras.layers.TextVectorization(max_tokens=20000, output_mode="int", output_sequence_length=200)
vectorizer.adapt(X_train)
print("örnek vektör:", vectorizer(["this movie was amazing"]))
model_1 = tf.keras.Sequential([tf.keras.Input(shape=(1,), dtype=tf.string), vectorizer, tf.keras.layers.Embedding(input_dim=20000, output_dim=64), tf.keras.layers.GlobalAveragePooling1D(), tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(1, activation="sigmoid")])
model_1.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
start_1 =time.time()
history_1 = model_1.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=64, callbacks=[early_stop])
sure_1 = time.time() - start_1
model_2 = tf.keras.Sequential([tf.keras.Input(shape=(1,), dtype=tf.string), vectorizer, tf.keras.layers.Embedding(input_dim=20000, output_dim=64), tf.keras.layers.LSTM(64), tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(1, activation="sigmoid")])
model_2.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
early_stop_2 = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
start_2 =time.time()
history_2 = model_2.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=64, callbacks=[early_stop_2])
sure_2 = time.time() - start_2

loss_1, acc_1 = model_1.evaluate(X_test, y_test)
loss_2, acc_2 = model_2.evaluate(X_test, y_test)
print(f"Model 1 -> Süre: {sure_1:.1f} sn | Test Loss: {loss_1:.4f} | Test Accuracy: {acc_1:.4f}")
print(f"Model 2 -> Süre: {sure_2:.1f} sn | Test Loss: {loss_2:.4f} | Test Accuracy: {acc_2:.4f}")



y_pred_1 = (model_1.predict(X_test) >= 0.5).astype(int)
y_pred_2 = (model_2.predict(X_test) >= 0.5).astype(int)

print("\n--- MODEL 1 PERFORMANS METRİKLERİ ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_1))
print("Accuracy:", accuracy_score(y_test, y_pred_1))
print("Precision:", precision_score(y_test, y_pred_1))
print("Recall:", recall_score(y_test, y_pred_1))
print("F1 Score:", f1_score(y_test, y_pred_1))

print("\n--- MODEL 2 (LSTM) PERFORMANS METRİKLERİ ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_2))
print("Accuracy:", accuracy_score(y_test, y_pred_2))
print("Precision:", precision_score(y_test, y_pred_2))
print("Recall:", recall_score(y_test, y_pred_2))
print("F1 Score:", f1_score(y_test, y_pred_2))

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
y_pred_base = dummy.predict(X_test)
tablo = pd.DataFrame({
    "Model": ["Baseline", "Dense Model", "LSTM Model"],
    "Accuracy": [
        accuracy_score(y_test, y_pred_base),
        accuracy_score(y_test, y_pred_1),
        accuracy_score(y_test, y_pred_2),
    ],
    "Precision": [
        precision_score(y_test, y_pred_base),
        precision_score(y_test, y_pred_1),
        precision_score(y_test, y_pred_2),
    ],
    "Recall": [
        recall_score(y_test, y_pred_base),
        recall_score(y_test, y_pred_1),
        recall_score(y_test, y_pred_2),
    ],
    "F1 Score": [
        f1_score(y_test, y_pred_base),
        f1_score(y_test, y_pred_1),
        f1_score(y_test, y_pred_2),
    ],
})
print("\n--- ADIM 15: MODEL KARŞILAŞTIRMA TABLOSU ---")
print(tablo.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(history_1.history["accuracy"], label="Eğitim (Train)", marker="o")
axes[0].plot(history_1.history["val_accuracy"], label="Doğrulama (Val)", linestyle="--", marker="o")
axes[1].plot(history_1.history["loss"], label="Eğitim (Train)", marker="o")
axes[1].plot(history_1.history["val_loss"], label="Doğrulama (Val)", linestyle="--", marker="o")
axes[0].set_title("Model 1 - Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].set_title("Model 1 - Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
plt.tight_layout()
plt.savefig("egitim_grafikleri.png")


import json

os.makedirs("models", exist_ok=True)

# 1. Kelime sözlüğünü (vocabulary) kaydet
vocab = vectorizer.get_vocabulary()
with open("models/vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)

# 2. Sadece sayısal katmanlardan oluşan temiz bir kopya model oluştur ve .keras olarak kaydet
clean_model = tf.keras.Sequential([
    tf.keras.Input(shape=(200,), dtype=tf.int64),
    *model_1.layers[1:]  # vectorizer hariç Embedding, Pooling, Dropout, Dense katmanları
])
clean_model.save("models/reviewlens_model.keras")
print("Model ve sözlük başarıyla kaydedildi!")

plt.show()





