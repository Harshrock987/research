PDF_PATH = "/mnt/data/1577e6c0-3d16-4ee9-afa5-cc85c1ff31d9.pdf"

import sys, subprocess, importlib, os, time
def ensure_package(import_name, pip_name=None):
    pip_name = pip_name or import_name
    try:
        importlib.import_module(import_name)
        return False
    except Exception:
        print(f"Installing {pip_name} ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pip_name])
        time.sleep(0.2)
        print(f"{pip_name} installed.", flush=True)
        return True

for imp, pip in [
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("joblib", "joblib")
]:
    ensure_package(imp, pip)

tf_installed = ensure_package("tensorflow", "tensorflow") or ("tensorflow" in sys.modules)

print("\nSetup complete (install checks done). Now importing libraries...", flush=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import IFrame, display, HTML
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib

try:
    import tensorflow as tf
except:
    tf = None

print("Python:", sys.version.splitlines()[0], flush=True)
import sklearn
print("scikit-learn:", sklearn.__version__, "  TensorFlow:", getattr(tf, "__version__", "not installed"), flush=True)

try:
    print("\nAttempting to display PDF from:", PDF_PATH, flush=True)
    if os.path.exists(PDF_PATH):
        dst = "/content/" + os.path.basename(PDF_PATH)
        try:
            with open(PDF_PATH, "rb") as srcf, open(dst, "wb") as dstf:
                dstf.write(srcf.read())
            print("Copied PDF to:", dst, flush=True)
            display(IFrame(dst, width=900, height=600))
        except Exception as copy_err:
            print("Could not copy file to /content. Error:", copy_err, flush=True)
            try:
                display(IFrame(PDF_PATH, width=900, height=600))
            except:
                print("IFrame display failed.", flush=True)
    else:
        print("File not found at the given path on this runtime:", PDF_PATH, flush=True)
        display(HTML("<b>Upload your PDF to Colab and set PDF_PATH accordingly.</b>"))
except Exception as e:
    print("Unexpected error while handling PDF:", e, flush=True)

print("\nStarting tabular demo (diabetes) — this should run quickly.", flush=True)

b = load_diabetes()
X = pd.DataFrame(b.data, columns=b.feature_names)
y_cont = b.target
y = (y_cont > np.median(y_cont)).astype(int)

print("Dataset shape:", X.shape, flush=True)
display(X.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"Accuracy: {acc:.4f}", flush=True)
print(f"ROC-AUC: {roc_auc:.4f}", flush=True)

print("\nClassification report:\n", flush=True)
print(classification_report(y_test, y_pred), flush=True)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.show()

feat_imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8,4))
sns.barplot(x=feat_imp.values, y=feat_imp.index)
plt.show()

joblib.dump(clf, "rf_diabetes_model.joblib")
print("Saved RandomForest model to rf_diabetes_model.joblib", flush=True)

if tf is None:
    print("\nSkipping image demo because TensorFlow is not available.", flush=True)
else:
    print("\nStarting image demo: small CNN on fashion_mnist.", flush=True)
    (img_x_train, img_y_train), (img_x_test, img_y_test) = tf.keras.datasets.fashion_mnist.load_data()
    N_TRAIN = 2000
    N_VAL = 500
    x_train = img_x_train[:N_TRAIN]; y_train_img = img_y_train[:N_TRAIN]
    x_val = img_x_test[:N_VAL]; y_val_img = img_y_test[:N_VAL]

    IMG_SIZE = (64,64)
    def prep_images_gray_to_rgb(X):
        X = X.astype("float32") / 255.0
        X = np.stack([X, X, X], axis=-1)
        X = tf.image.resize(X, IMG_SIZE).numpy()
        return X

    x_train = prep_images_gray_to_rgb(x_train)
    x_val = prep_images_gray_to_rgb(x_val)

    from tensorflow.keras import layers, models
    def make_small_cnn(input_shape=(64,64,3), num_classes=10):
        inp = layers.Input(shape=input_shape)
        x = layers.Conv2D(32, 3, activation="relu")(inp)
        x = layers.MaxPool2D()(x)
        x = layers.Conv2D(64, 3, activation="relu")(x)
        x = layers.MaxPool2D()(x)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        out = layers.Dense(num_classes, activation="softmax")(x)
        m = models.Model(inp, out)
        m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return m

    img_model = make_small_cnn()
    img_model.summary()

    history = img_model.fit(x_train, y_train_img, validation_data=(x_val, y_val_img), epochs=3, batch_size=32)
    val_loss, val_acc = img_model.evaluate(x_val, y_val_img, verbose=0)
    print(f"Image model validation accuracy: {val_acc:.4f}", flush=True)

print("\nAll done.", flush=True)
