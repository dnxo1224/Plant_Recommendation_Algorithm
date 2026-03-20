import koreanize_matplotlib
import pandas as pd
import numpy as np
from scipy.spatial.distance import euclidean
from sklearn.manifold import MDS
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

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

# MDS 객체 생성 및 변환 수행 (3차원)
mds = MDS(n_components=3, dissimilarity='precomputed', random_state=42)
mds_coords = mds.fit_transform(distance_matrix)

# 시각화
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 색상 팔레트 추가
colors = sns.color_palette('coolwarm', as_cmap=True)

# 전체 식물을 파란색 점으로 표시
scatter = ax.scatter(mds_coords[:, 0], mds_coords[:, 1], mds_coords[:, 2],
                     c=np.arange(len(df)), cmap=colors, s=100, alpha=0.8, edgecolor='k', label='Plants')

# 모든 식물의 이름을 3D 플롯에 표시
for i in range(len(df)):
    ax.text(mds_coords[i, 0], mds_coords[i, 1], mds_coords[i, 2], df['식물 이름'][i],
            fontsize=9, color='black', weight='bold')

# 선택한 식물의 이름
selected_plant_name = "목베고니아14"
selected_index = df[df['식물 이름'] == selected_plant_name].index[0]

# 선택한 식물을 빨간색으로 표시
ax.scatter(mds_coords[selected_index, 0], mds_coords[selected_index, 1], mds_coords[selected_index, 2],
           c='red', s=150, marker='X', edgecolor='black', label='Selected Plant')
ax.text(mds_coords[selected_index, 0], mds_coords[selected_index, 1], mds_coords[selected_index, 2],
        df['식물 이름'][selected_index], fontsize=12, weight='bold', color='red')

# 가장 유사한 식물 찾기
similarities = distance_matrix[selected_index]
closest_index = np.argmin([similarities[i] if i != selected_index else np.inf for i in range(len(similarities))])
ax.scatter(mds_coords[closest_index, 0], mds_coords[closest_index, 1], mds_coords[closest_index, 2],
           c='green', s=150, marker='o', edgecolor='black', label='Most Similar Plant')
ax.text(mds_coords[closest_index, 0], mds_coords[closest_index, 1], mds_coords[closest_index, 2],
        df['식물 이름'][closest_index], fontsize=12, weight='bold', color='green')

# 축 레이블 설정
ax.set_xlabel('X', fontsize=12)
ax.set_ylabel('Y', fontsize=12)
ax.set_zlabel('Z', fontsize=12)
plt.title('Euclidean Distances를 이용한 식물간의 유사도', fontsize=16, weight='bold')

# 컬러바 추가
cbar = plt.colorbar(scatter)
cbar.set_label('Plant Index', rotation=270, labelpad=15)

# 범례 및 그리드
plt.legend(loc='upper right', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

plt.show()

# 출력 가장 유사한 식물 이름
print(f"가장 유사한 식물: {df['식물 이름'][closest_index]}")
