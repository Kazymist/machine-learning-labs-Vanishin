import os
import sys
import zipfile
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.callbacks import EarlyStopping

ZIP_PATH = "archive.zip"
DATA_DIR = "tiny-imagenet-200"
MODEL_PATH = "tiny_imagenet_cnn.keras"

IMG_SIZE = (64, 64)
BATCH_SIZE = 64
EPOCHS = 15


def download_and_extract():
    if os.path.exists(DATA_DIR):
        return
    if not os.path.exists(ZIP_PATH):
        sys.exit(f"Ошибка: Файл {ZIP_PATH} не найден!")
    print(f"Распаковываем {ZIP_PATH}...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall(".")


def load_data():
    print("Загрузка обучающих данных (это займет пару минут)...")
    train_dir = os.path.join(DATA_DIR, "train")
    class_names = sorted(os.listdir(train_dir))
    class_indices = {name: i for i, name in enumerate(class_names)}

    X_train = []
    Y_train = []

    for c_name in class_names:
        c_dir = os.path.join(train_dir, c_name)
        if not os.path.isdir(c_dir): continue
        for img_name in os.listdir(c_dir):
            # Более надежная проверка расширений
            if img_name.lower().endswith(('.jpeg', '.jpg', '.png')):
                img_path = os.path.join(c_dir, img_name)
                try:
                    img = image.load_img(img_path, target_size=IMG_SIZE)
                    x = image.img_to_array(img) / 255.0
                    X_train.append(x)
                    Y_train.append(class_indices[c_name])
                except Exception as e:
                    pass

    print("Загрузка валидационных данных...")
    val_dir = os.path.join(DATA_DIR, "val")
    val_annot = os.path.join(val_dir, "val_annotations.txt")

    X_val = []
    Y_val = []

    with open(val_annot, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                img_name, c_name = parts[0], parts[1]
                # Ищем картинку в папке images
                img_path = os.path.join(val_dir, "images", img_name)
                if os.path.exists(img_path):
                    try:
                        img = image.load_img(img_path, target_size=IMG_SIZE)
                        x = image.img_to_array(img) / 255.0
                        X_val.append(x)
                        Y_val.append(class_indices[c_name])
                    except Exception as e:
                        pass

    # КРИТИЧЕСКАЯ ПРОВЕРКА
    if len(X_train) == 0:
        sys.exit("ОШИБКА: Не найдено ни одной обучающей картинки! Проверьте папку tiny-imagenet-200.")
    if len(X_val) == 0:
        sys.exit("ОШИБКА: Не найдено ни одной валидационной картинки!")

    X_train = np.array(X_train)
    Y_train = tf.keras.utils.to_categorical(Y_train, num_classes=200)
    X_val = np.array(X_val)
    Y_val = tf.keras.utils.to_categorical(Y_val, num_classes=200)

    print(f"Успешно загружено: {len(X_train)} train, {len(X_val)} val")
    return X_train, Y_train, X_val, Y_val, class_names


def build_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def mode_train():
    download_and_extract()
    X_train, Y_train, X_val, Y_val, _ = load_data()

    model = build_model(200)
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    print("Начинаем обучение...")
    model.fit(X_train, Y_train,
              validation_data=(X_val, Y_val),
              batch_size=BATCH_SIZE,
              epochs=EPOCHS,
              callbacks=[early_stop])

    loss, acc = model.evaluate(X_val, Y_val)
    print(f"Точность на val: {acc:.4f}")
    model.save(MODEL_PATH)
    print(f"Модель сохранена в {MODEL_PATH}")


def mode_predict(target):
    model = load_model(MODEL_PATH)
    class_names = sorted(os.listdir(os.path.join(DATA_DIR, "train")))

    if os.path.isdir(target):
        files = [os.path.join(target, f) for f in sorted(os.listdir(target))
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        for f in files:
            img = image.load_img(f, target_size=IMG_SIZE)
            x = image.img_to_array(img) / 255.0
            x = np.expand_dims(x, axis=0)
            preds = model.predict(x, verbose=0)[0]
            idx = int(np.argmax(preds))
            print(f"Файл: {os.path.basename(f)} -> {class_names[idx]} ({preds[idx]:.2f})")
    elif os.path.isfile(target):
        img = image.load_img(target, target_size=IMG_SIZE)
        x = image.img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        preds = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(preds))
        print(f"Файл: {target} -> {class_names[idx]} ({preds[idx]:.4f})")


def main():
    if len(sys.argv) < 2:
        print("Режимы: train | predict <путь>")
        sys.exit(1)
    if sys.argv[1] == "train":
        mode_train()
    elif sys.argv[1] == "predict" and len(sys.argv) >= 3:
        mode_predict(sys.argv[2])


if __name__ == "__main__":
    main()