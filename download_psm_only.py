"""
下载PSM数据集脚本
"""
import os
import pandas as pd
from datasets import load_dataset

HUGGINGFACE_REPO = "thuml/Time-Series-Library"
DATASET_DIR = r"l:\AI\Trae\Time-Series-Library-0319-AnalyzeDatasets\LLM_Kimi\dataset"

def download_psm_dataset():
    """下载PSM数据集"""
    print("正在下载 PSM...")
    try:
        ds_data = load_dataset(HUGGINGFACE_REPO, name="PSM-data")
        ds_label = load_dataset(HUGGINGFACE_REPO, name="PSM-label")

        train_df = ds_data["train"].to_pandas()
        test_df = ds_data["test"].to_pandas()
        test_label_df = ds_label[next(iter(ds_label))].to_pandas()

        psm_dir = os.path.join(DATASET_DIR, "PSM")
        os.makedirs(psm_dir, exist_ok=True)

        train_df.to_csv(os.path.join(psm_dir, "train.csv"), index=False)
        test_df.to_csv(os.path.join(psm_dir, "test.csv"), index=False)
        test_label_df.to_csv(os.path.join(psm_dir, "test_label.csv"), index=False)
        print(f"已保存 PSM 数据集到: {psm_dir}")
        print(f"  - train.csv: {len(train_df)} 行")
        print(f"  - test.csv: {len(test_df)} 行")
        print(f"  - test_label.csv: {len(test_label_df)} 行")
    except Exception as e:
        print(f"下载 PSM 失败: {e}")

if __name__ == "__main__":
    os.makedirs(DATASET_DIR, exist_ok=True)
    print(f"数据集将保存到: {DATASET_DIR}")
    download_psm_dataset()
