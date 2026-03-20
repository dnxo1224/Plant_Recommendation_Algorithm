import koreanize_matplotlib
import pandas as pd
import numpy as np
from scipy.spatial.distance import euclidean
from sklearn.manifold import MDS
import matplotlib.pyplot as plt
import seaborn as sns

# 스타일을 seaborn으로 설정

# CSV 파일 불러오기
df = pd.read_csv('식물 특징 for 시각화_정형.csv', encoding='euc-kr')

# 각 열에 대해 유클리드 거리 계산할 열 목록
columns_to_compare = ['관리 요구도', '분류 코드명', '생육형태', '꽃', '광요구도']

# 열 데이터 수치 변환 및 유클리드 거리 계산
data = df[columns_to_compare].apply(pd.to_numeric, errors='coerce').fillna(0).values
distance_matrix = np.zeros((len(data), len(data)))

for i in range(len(data)):
    for j in range(len(data)):
        distance_matrix[i, j] = euclidean(data[i], data[j])

# MDS 객체 생성 및 변환 수행
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
mds_coords = mds.fit_transform(distance_matrix)

# 시각화
fig, ax = plt.subplots(figsize=(12, 10))

# 색상 팔레트 추가
colors = sns.color_palette('coolwarm', as_cmap=True)

# 전체 식물을 파란색 점으로 표시
scatter = ax.scatter(mds_coords[:, 0], mds_coords[:, 1],
                     c=np.arange(len(df)), cmap=colors, s=100, alpha=0.8, edgecolor='k', label='Plants')

# 선택한 식물의 이름
selected_plant_name = "목베고니아14"
selected_index = df[df['식물 이름'] == selected_plant_name].index[0]

# 선택한 식물을 빨간색으로 표시
ax.scatter(mds_coords[selected_index, 0], mds_coords[selected_index, 1],
           c='red', s=150, marker='X', edgecolor='black', label='Selected Plant')
ax.annotate(df['식물 이름'][selected_index],
            (mds_coords[selected_index, 0], mds_coords[selected_index, 1]), fontsize=12, weight='bold', color='red')

# 가장 유사한 식물 찾기
similarities = distance_matrix[selected_index]
closest_index = np.argmin([similarities[i] if i != selected_index else np.inf for i in range(len(similarities))])
ax.scatter(mds_coords[closest_index, 0], mds_coords[closest_index, 1],
           c='green', s=150, marker='o', edgecolor='black', label='Most Similar Plant')
ax.annotate(df['식물 이름'][closest_index],
            (mds_coords[closest_index, 0], mds_coords[closest_index, 1]), fontsize=12, weight='bold', color='green')

# x축, y축의 간격을 동일하게 설정
ax.set_aspect('equal', 'box')

# 컬러바 추가
cbar = plt.colorbar(scatter)
cbar.set_label('Plant Index', rotation=270, labelpad=15)

plt.xlabel('MDS Dimension 1', fontsize=14)
plt.ylabel('MDS Dimension 2', fontsize=14)
plt.title('MDS Visualization of Euclidean Distances', fontsize=16, weight='bold')

# 범례 및 그리드
plt.legend(loc='upper right', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

plt.show()

# 출력 가장 유사한 식물 이름
print(f"가장 유사한 식물: {df['식물 이름'][closest_index]}")
