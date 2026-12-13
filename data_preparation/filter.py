import pandas as pd

# 1. Đọc file pickle
# Thay 'du_lieu_cua_ban.pkl' bằng đường dẫn file thực tế của bạn
# df = pd.read_pickle(r'data-ai-slop-detector/final_detection.pkl')

df = pd.read_pickle(r'data-ai-slop-detector/add_dist.pkl')

# Kiểm tra sơ bộ dữ liệu (tùy chọn)
print("Số lượng dòng ban đầu:", len(df))

# 2. Lọc dữ liệu
# Điều kiện: (ai_confidence > 0.7) HOẶC (ai_confidence < 0.3)
# Dấu '|' đại diện cho phép toán OR trong Pandas
df_filtered1 = df[(df['ai_confidence'] > 0.75) | (df['ai_confidence'] < 0.25)]
df_filtered2 = df[(df['ai_confidence'] > 0.85) | (df['ai_confidence'] < 0.15)]
df_filtered3 = df[(df['ai_confidence'] > 0.9) | (df['ai_confidence'] < 0.1)]
df_filtered4 = df[(df['ai_confidence'] > 0.95) | (df['ai_confidence'] < 0.05)]
df_filtered5 = df[(df['ai_confidence'] > 0.99) | (df['ai_confidence'] < 0.01)]
df_filtered6 = df[(df['ai_confidence'] > 0.99) | (df['ai_confidence'] < 0.2)]
df_filtered7 = df[(df['ai_confidence'] > 0.99) | (df['ai_confidence'] < 0.15)]

# 3. Kiểm tra kết quả
# print("Số lượng dòng sau khi lọc:", len(df_filtered))
# print(df_filtered[['ai_confidence']].head()) # Xem thử cột confidence

# # 4. Lưu lại ra file mới (nếu cần)
df_filtered1.to_pickle(r'data-ai-slop-detector/filtered/filtered1.pkl')
df_filtered2.to_pickle(r'data-ai-slop-detector/filtered/filtered2.pkl')
df_filtered3.to_pickle(r'data-ai-slop-detector/filtered/filtered3.pkl')
df_filtered4.to_pickle(r'data-ai-slop-detector/filtered/filtered4.pkl')
df_filtered5.to_pickle(r'data-ai-slop-detector/filtered/filtered5.pkl')
df_filtered6.to_pickle(r'data-ai-slop-detector/filtered/filtered6.pkl')
df_filtered7.to_pickle(r'data-ai-slop-detector/filtered/filtered7.pkl')