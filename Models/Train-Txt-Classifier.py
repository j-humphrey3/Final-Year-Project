import os
import glob
import trafilatura
import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk
import evaluate
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
import numpy as np

# saving/loading the processed dataset
CACHE_PATH = "processed_dataset"

# 1 extract main text from HTML with trafilatura
def extract_text_from_html(file_path):
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            html_content = f.read()
        # get main content
        extracted = trafilatura.extract(html_content)
        if extracted:
            return extracted
        else:
            return ""  #return empty if nothing extracted
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return ""

def load_dataset_from_files(html_dir, label):
    texts = []
    labels = []
    # grab all HTML files in the directory and subdirectories
    pattern = os.path.join(html_dir, "**", "*.html")
    file_list = glob.glob(pattern, recursive=True)
    print(f"Found {len(file_list)} files in {html_dir}")
    for file_path in file_list:
        text = extract_text_from_html(file_path)
        # skip if text is empty or too short
        if text and len(text) > 50:
            texts.append(text)
            labels.append(label)
    return texts, labels

def create_and_cache_dataset():
    # set folder paths for your dataset structure
    # train/validate/test phases

    train_legit_dir = "../Dataset/TxtDS/train/Legit"
    train_scam_dir  = "../Dataset/TxtDS/train/Scam"

    val_legit_dir   = "../Dataset/TxtDS/val/Legit"
    val_scam_dir    = "../Dataset/TxtDS/val/Scam"

    test_legit_dir  = "../Dataset/TxtDS/test/Legit"
    test_scam_dir   = "../Dataset/TxtDS/test/Scam"
    
    #load training data
    train_legit_texts, train_legit_labels = load_dataset_from_files(train_legit_dir, label=0)
    train_scam_texts, train_scam_labels   = load_dataset_from_files(train_scam_dir, label=1)
    train_texts = train_legit_texts + train_scam_texts
    train_labels = train_legit_labels + train_scam_labels
    print(f"Total training examples: {len(train_texts)}")
    
    #load validation data
    val_legit_texts, val_legit_labels = load_dataset_from_files(val_legit_dir, label=0)
    val_scam_texts, val_scam_labels   = load_dataset_from_files(val_scam_dir, label=1)
    val_texts = val_legit_texts + val_scam_texts
    val_labels = val_legit_labels + val_scam_labels
    print(f"Total validation examples: {len(val_texts)}")
    
    #load test data
    test_legit_texts, test_legit_labels = load_dataset_from_files(test_legit_dir, label=0)
    test_scam_texts, test_scam_labels   = load_dataset_from_files(test_scam_dir, label=1)
    test_texts = test_legit_texts + test_scam_texts
    test_labels = test_legit_labels + test_scam_labels
    print(f"Total test examples: {len(test_texts)}")
    
    # Create dataframes for each split
    train_df = pd.DataFrame({"text": train_texts, "label": train_labels})
    val_df   = pd.DataFrame({"text": val_texts,   "label": val_labels})
    test_df  = pd.DataFrame({"text": test_texts,  "label": test_labels})
    
    # Convert each dataframe to a hugging face dataset
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset   = Dataset.from_pandas(val_df)
    test_dataset  = Dataset.from_pandas(test_df)
    
    # combine splits into a dict and save to disk
    dataset_dict = DatasetDict({
        "train": train_dataset,
        "val": val_dataset,
        "test": test_dataset
    })
    dataset_dict.save_to_disk(CACHE_PATH)
    return train_dataset, val_dataset, test_dataset

# load cached dataset if it exists, else create and cache it
#https://huggingface.co/docs/datasets/en/cache
#https://stackoverflow.com/questions/72021814/how-do-i-save-a-huggingface-dataset
if os.path.exists(CACHE_PATH):
    print("Loading processed dataset from disk...")
    dataset_dict = load_from_disk(CACHE_PATH)
    train_dataset = dataset_dict["train"]
    val_dataset   = dataset_dict["val"]
    test_dataset  = dataset_dict["test"]
else:
    print("Processing dataset and saving to disk...")
    train_dataset, val_dataset, test_dataset = create_and_cache_dataset()

# AI helped configure Hugging Face map() with multiprocessing and proper batched tokenisation
# 2 tokenisation using distilbert tokeniser (uncased)
model_name = "distilbert-base-uncased"
tokeniser = DistilBertTokenizerFast.from_pretrained(model_name)

def tokenise_function(example):
    return tokeniser(example["text"], truncation=True, max_length=512)

# tokenise datasets in batches using multiple processes
train_dataset = train_dataset.map(tokenise_function, batched=True, num_proc=8)
val_dataset   = val_dataset.map(tokenise_function, batched=True, num_proc=8)
test_dataset  = test_dataset.map(tokenise_function, batched=True, num_proc=8)

# drop raw text column to save memory
#(once tokenised the raw text is no longer needed)
train_dataset = train_dataset.remove_columns(["text"])
val_dataset   = val_dataset.remove_columns(["text"])
test_dataset  = test_dataset.remove_columns(["text"])

# set dataset format to Pytorch tensors
train_dataset.set_format("torch")
val_dataset.set_format("torch")
test_dataset.set_format("torch")

# collate data for dynamic padding - reduce unnecasary padding, improve efficiency
data_collator = DataCollatorWithPadding(tokenizer=tokeniser)

# 3 load pre-trained DistilBERT for sequence classification
model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 4 evaluation metrics- accuracy and weighted F1
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="weighted")
    return {"accuracy": accuracy["accuracy"], "f1": f1["f1"]}

# 5 training args
training_args = TrainingArguments(
    output_dir="./distilbert_html_classifier",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    dataloader_num_workers=8,
)

# AI assisted with integrating compute_metrics and Trainer API correctly
#6 initialise Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset, # use validation set during training
    tokenizer=tokeniser,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

#7 train
trainer.train()

#8 evaluate on test set and print results
eval_results = trainer.evaluate(eval_dataset=test_dataset)
print("Evaluation results on Test Set:")
print(eval_results)