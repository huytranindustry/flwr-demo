import os
import pandas as pd


def merge_bearing_files(
    dataset_path: str = "cache",
    output_dir: str = "processed",
    output_filename: str = "bearing_merged_3.csv",
) -> pd.DataFrame:
    """
    Đọc toàn bộ file trong `dataset_path`, gộp lại thành 1 DataFrame
    và lưu ra CSV trong `output_dir/output_filename`.

    Giả định:
    - Mỗi file là TSV (sep='\\t'), không header
    - Mỗi file có đúng 8 cột
    - Tên file có dạng: YYYY.MM.DD.HH.MM.SS (ví dụ: 2003.10.22.12.06.24)
    """
    all_dfs = []

    for filename in sorted(os.listdir(dataset_path)):
        # Bỏ file ẩn (.DS_Store, ...)
        if filename.startswith("."):
            continue

        file_path = os.path.join(dataset_path, filename)
        if not os.path.isfile(file_path):
            continue

        # Đọc toàn bộ dữ liệu trong file: 8 cột, tab-separated, không header
        df_raw = pd.read_csv(file_path, sep="\t", header=None)

        if df_raw.shape[1] != 8:
            raise ValueError(
                f"File {filename} có {df_raw.shape[1]} cột, nhưng kỳ vọng 8 cột."
            )

        # Gán tên cột
        df_raw.columns = [
            "B1_a",
            "B1_b",
            "B2_a",
            "B2_b",
            "B3_a",
            "B3_b",
            "B4_a",
            "B4_b",
        ]

        # Làm tròn 4 chữ số thập phân
        df_raw = df_raw.round(4)

        # Không thêm timestamp / source_file vào dữ liệu train
        all_dfs.append(df_raw)

    if not all_dfs:
        raise RuntimeError(f"Không tìm thấy file dữ liệu trong thư mục {dataset_path}")

    # Gộp tất cả lại theo đúng thứ tự thời gian của filename (đã sorted ở trên)
    data = pd.concat(all_dfs, ignore_index=True)

    # Tạo thư mục output nếu chưa có
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)

    # Lưu CSV chỉ với 8 cột cảm biến
    data.to_csv(output_path, index=False)
    print(f"✔ Đã lưu file merged CSV tại: {output_path}")
    print(f"   Số dòng: {len(data)}, số cột: {data.shape[1]}")

    return data


if __name__ == "__main__":
    # Chạy trực tiếp: python merge_bearing_files.py
    merge_bearing_files()
