import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
import os


tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(8)

# Paths and constants
BASE_DIR   = "/home/josh/Desktop/CO3201/Dataset/ImgDS"
TRAIN_DIR  = os.path.join(BASE_DIR, "train")
VAL_DIR    = os.path.join(BASE_DIR, "val")
TEST_DIR   = os.path.join(BASE_DIR, "test")

IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
WARMUP_EPOCHS = 5
FINE_TUNE_EPOCHS = 15  # Can increase if needed
TOTAL_EPOCHS = WARMUP_EPOCHS + FINE_TUNE_EPOCHS

#Dataset loading with preprocessing for EfficientNet
def load_dataset(path, shuffle=True):
    ds = tf.keras.utils.image_dataset_from_directory(
        path,
        label_mode='binary',
        batch_size=BATCH_SIZE,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        shuffle=shuffle
    )
    ds = ds.map(lambda x, y: (preprocess_input(x), y))  #apply EfficientNet preprocessing
    return ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

train_ds = load_dataset(TRAIN_DIR, shuffle=True)
val_ds   = load_dataset(VAL_DIR, shuffle=False)
test_ds  = load_dataset(TEST_DIR, shuffle=False)

# build model using effnetb0 as feature extractor
base_model = EfficientNetB0(include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), weights="imagenet", pooling='avg')
base_model.trainable = False  #freeze for warm-up

model = models.Sequential([
    base_model,
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')  #binary classification
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
)

#callbacks
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = callbacks.ModelCheckpoint("efficientnet_popup_classifier.keras", monitor='val_loss', save_best_only=True)
csv_logger = callbacks.CSVLogger("efficientnet_training_log.csv")

# AI helped explain the reasoning behind freezing base_model during warmup and unfreezing for fine-tuning
# as well as structuring its implementation

print("\nWarm up training with frozen base")
history_warmup = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=WARMUP_EPOCHS,
    callbacks=[early_stop, checkpoint, csv_logger]
)

# unfreeze base and fine-tune
print("\nFine tune efficientnet base")
base_model.trainable = True
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),  #Lower LR for fine tuning
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
)

history_finetune = model.fit(
    train_ds,
    validation_data=val_ds,
    initial_epoch=history_warmup.epoch[-1] + 1,
    epochs=TOTAL_EPOCHS,
    callbacks=[early_stop, checkpoint, csv_logger]
)



test_loss, test_acc, test_precision, test_recall = model.evaluate(test_ds)
print(f"Test Loss: {test_loss:.3f}")
print(f"Test Accuracy: {test_acc:.3f}")
print(f"Test Precision: {test_precision:.3f}")
print(f"Test Recall: {test_recall:.3f}")


model.save("final_efficientnet_popup_classifier.keras")
