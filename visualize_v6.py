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

# 선택한 식물의 이름
selected_plant_name = ("동백13")
selected_index = df[df['식물 이름'] == selected_plant_name].index[0]

# 선택한 식물과의 거리가 임계값 이내인 식물만 필터링 (근처 값)
threshold = 1.5  # 임계값 설정 (유클리드 거리)
nearby_indices = [i for i in range(len(df)) if distance_matrix[selected_index, i] <= threshold]

# 시각화
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 색상 팔레트 추가
colors = sns.color_palette('coolwarm', as_cmap=True)

# 근처에 있는 식물들만 파란색 점으로 표시
scatter = ax.scatter(mds_coords[nearby_indices, 0], mds_coords[nearby_indices, 1], mds_coords[nearby_indices, 2],
                     c=np.arange(len(nearby_indices)), cmap=colors, s=100, alpha=0.8, edgecolor='k', label='Nearby Plants')

# 모든 근처 식물의 이름을 3D 플롯에 표시
for i in nearby_indices:
    ax.text(mds_coords[i, 0], mds_coords[i, 1], mds_coords[i, 2], df['식물 이름'][i],
            fontsize=9, color='black', weight='bold')

# 축 레이블 설정
ax.set_xlabel('X', fontsize=12)
ax.set_ylabel('Y', fontsize=12)
ax.set_zlabel('Z', fontsize=12)
plt.title('선택한 식물 근처에 있는 식물들 시각화 (Euclidean Distances)', fontsize=16, weight='bold')

# 컬러바 추가
cbar = plt.colorbar(scatter)
cbar.set_label('Plant Index', rotation=270, labelpad=15)

# 범례 및 그리드
plt.legend(loc='upper right', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

plt.show()

# 출력: 근처에 있는 식물 이름들
nearby_plants = df['식물 이름'][nearby_indices]
print(f"선택한 식물({selected_plant_name}) 근처에 있는 식물들:")
print(nearby_plants)
