import os
import shutil
import random
import pandas as pd


BASE_DIR = os.path.expanduser("~/Desktop/CO3201/Dataset")
CSV_PATH = os.path.join(BASE_DIR, "PopupDB.csv")
SCAM_SCREEN_DIR = os.path.join(BASE_DIR, "Scam", "screenshots")
SCAM_HTML_DIR = os.path.join(BASE_DIR, "Scam", "html")
OUTPUT_DIR = os.path.join(BASE_DIR, "hybrid_scam_split")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
# test ratio is remaining
SCREEN_EXT = ".png"
HTML_EXT = ".html"


def make_output_dirs():
    #create split dirs
    for phase in ["train", "val", "test"]:
        for modality in ["Screenshots", "HTML"]:
            out_path = os.path.join(OUTPUT_DIR, phase, modality)
            os.makedirs(out_path, exist_ok=True)

def load_and_deduplicate_csv(csv_path):
    #remove duplicate popups via repeated hash
    # AI assistance was used to help write the pandas logic for CSV loading and deduplication
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["UID", "Hash", "Ip"])
    df["UID"] = df["UID"].astype(str).str.strip()
    df["Hash"] = df["Hash"].astype(str).str.strip()
    df["Ip"] = df["Ip"].astype(str).str.strip()
    dedup_df = df.drop_duplicates(subset="Hash", keep="first")
    print(f"Loaded {len(df)} records. {len(dedup_df)} remain after dedupe")
    return dedup_df

def group_by_ip(df):
    #group records by ip in a dict {ip: [UID, UID, ...]}
    groups = {}
    for _, row in df.iterrows():
        uid = row["UID"]
        ip = row["Ip"]
        groups.setdefault(ip, []).append(uid)
    print(f"Found {len(groups)} unique IP groups.")
    return groups

def split_groups(groups):
    """shuffle groups and split into phases
    returns three lists of group keys (train_keys, val_keys, test_keys)
    """
    group_keys = list(groups.keys())
    random.shuffle(group_keys)
    total_uids = sum(len(uids) for uids in groups.values())
    
    train_threshold = total_uids * TRAIN_RATIO
    val_threshold = total_uids * (TRAIN_RATIO + VAL_RATIO)
    
    train_keys, val_keys, test_keys = [], [], []
    running_total = 0
    
    for key in group_keys:
        count = len(groups[key])
        if running_total < train_threshold:
            train_keys.append(key)
        elif running_total < val_threshold:
            val_keys.append(key)
        else:
            test_keys.append(key)
        running_total += count
        
    print(f"Split into ~{train_threshold:.0f} train UIDs, ~{total_uids - train_threshold - (total_uids * VAL_RATIO):.0f} test UIDs, "
          f"and ~{val_threshold - train_threshold:.0f} val UIDs (Total {total_uids} UIDs).")
    return train_keys, val_keys, test_keys

def copy_files(groups, split_keys, phase, src_dir, file_ext, modality_name):
    #copy files for each UID in groups whose key is in split_keys. src_dir > OUTPUT_DIR/phase/modality_name
    count = 0
    dest_dir = os.path.join(OUTPUT_DIR, phase, modality_name)
    
    for key in split_keys:
        for uid in groups[key]:
            src_file = os.path.join(src_dir, uid + file_ext)
            dst_file = os.path.join(dest_dir, uid + file_ext)
            if os.path.exists(src_file): #popupdb records exist which do not translate to either screrenshot or html
                shutil.copy2(src_file, dst_file)
                count += 1
    print(f"[{phase}][{modality_name}]: Copied {count} files.")



def main():
    make_output_dirs()
    df = load_and_deduplicate_csv(CSV_PATH)
    groups = group_by_ip(df)
    train_keys, val_keys, test_keys = split_groups(groups)

    # copy files into split structure
    print("\nCopying screenshot files...")
    copy_files(groups, train_keys, "train", SCAM_SCREEN_DIR, SCREEN_EXT, "Screenshots")
    copy_files(groups, val_keys, "val", SCAM_SCREEN_DIR, SCREEN_EXT, "Screenshots")
    copy_files(groups, test_keys, "test", SCAM_SCREEN_DIR, SCREEN_EXT, "Screenshots")

    print("\nCopying HTML files...")
    copy_files(groups, train_keys, "train", SCAM_HTML_DIR, HTML_EXT, "HTML")
    copy_files(groups, val_keys, "val", SCAM_HTML_DIR, HTML_EXT, "HTML")
    copy_files(groups, test_keys, "test", SCAM_HTML_DIR, HTML_EXT, "HTML")


if __name__ == "__main__":
    main()

