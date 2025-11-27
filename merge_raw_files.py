# merge_raw_files.py
import os
import pandas as pd

def merge_raw_files(
    dataset_path: str = "datasets",
    output_dir: str = "processed",
    output_filename: str = "final_dataset.csv",
):
    all_dfs = []

    for filename in sorted(os.listdir(dataset_path)):
        if filename.startswith("."):
            continue

        file_path = os.path.join(dataset_path, filename)
        if not os.path.isfile(file_path):
            continue

        df = pd.read_csv(file_path, sep="\t", header=None)

        if df.shape[1] != 8:
            raise ValueError(f"{filename}: {df.shape[1]} column, expected 8 columns")

        df.columns = ["B1_a","B1_b","B2_a","B2_b","B3_a","B3_b","B4_a","B4_b"]
        df = df.round(4)

        all_dfs.append(df)

        print(f"   Number of row: {len(df)}, Number of columns: {df.shape[1]}")

    if not all_dfs:
        raise RuntimeError(f"File not found in: {dataset_path}")

    merged = pd.concat(all_dfs, ignore_index=True)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, output_filename)
    merged.to_csv(out_path, index=False)

    print(f"✔ Saved merged: {output_dir}/{out_path}")
    print(f"   Rows: {len(merged)}, Cols: {merged.shape[1]}")

    return merged

if __name__ == "__main__":
    merge_raw_files()
