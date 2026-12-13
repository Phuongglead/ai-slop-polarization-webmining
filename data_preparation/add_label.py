import pandas as pd

# 1. Đọc file CSV và file PKL
# Thay 'input_file.csv' và 'input_file.pkl' bằng tên file thực tế của bạn
df_pkl1 = pd.read_pickle(r'data-ai-slop-detector/final_detection.pkl')
df_pkl = pd.read_pickle(r'data-ai-slop-detector/classifier_data_prepared.pkl')

# Kiểm tra xem số lượng hàng có khớp nhau không (Bước an toàn)
if len(df_pkl1) != len(df_pkl):
    print(f"Cảnh báo: File CSV có {len(df_pkl1)} dòng, nhưng file PKL có {len(df_pkl)} dòng.")
    print("Việc ghép nối có thể bị lệch hoặc tạo ra giá trị rỗng (NaN).")
else:
    print("Số lượng dòng khớp nhau. Đang tiến hành ghép...")

# 2. Thêm cột label vào DataFrame của CSV
# Giả sử tên cột trong file pkl là 'label'. Nếu khác, hãy đổi tên cho đúng.
# Sử dụng .values để đảm bảo copy theo vị trí dòng, bỏ qua index (tránh lỗi lệch index)
try:
    # df_pkl1['label'] = df_pkl['label'].values
    df_pkl1['dist_to_centroid_0'] = df_pkl['dist_to_centroid_0'].values
    df_pkl1['dist_to_centroid_1'] = df_pkl['dist_to_centroid_1'].values
    # df_pkl1['ai_confidence'] = df_pkl['ai_confidence'].values
except KeyError:
    # Trường hợp file pkl không phải DataFrame mà là Series hoặc list, hoặc sai tên cột
    print("Không tìm thấy cột tên 'label' hoặc định dạng pkl khác biệt. Đang thử gán trực tiếp...")
    df_pkl1['label'] = df_pkl

# 3. Lưu ra file CSV mới
df_pkl1.to_pickle('data-ai-slop-detector/add_dist.pkl')

print("Hoàn tất! File mới là 'add_dist.pkl'")