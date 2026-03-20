import koreanize_matplotlib
import pandas as pd
import numpy as np
from scipy.spatial.distance import euclidean
from sklearn.manifold import MDS
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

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

# 전체 식물을 파란색 점으로 표시
scatter = ax.scatter(mds_coords[:, 0], mds_coords[:, 1], mds_coords[:, 2],
                     c='blue', s=100, alpha=0.8, edgecolor='k', label='Plants')

# 선택한 식물의 이름
selected_plant_name = "목베고니아14"
selected_index = df[df['식물 이름'] == selected_plant_name].index[0]

# 선택한 식물을 빨간색으로 표시
ax.scatter(mds_coords[selected_index, 0], mds_coords[selected_index, 1], mds_coords[selected_index, 2],
           c='red', s=150, marker='X', edgecolor='black', label='Selected Plant')

# 마우스 오버 시 이름을 표시하는 함수
tooltip = ax.text2D(0.05, 0.95, "", transform=ax.transAxes, fontsize=12, color="black")


def on_move(event):
    if event.inaxes == ax:
        # 마우스 위치
        x, y = event.xdata, event.ydata

        # 마우스 좌표와 가장 가까운 점 찾기
        distances = np.sqrt((mds_coords[:, 0] - x) ** 2 + (mds_coords[:, 1] - y) ** 2)
        closest_index = np.argmin(distances)

        # 툴팁 업데이트
        if distances[closest_index] < 1:  # 가까운 거리 설정 (임의로 0.1로 설정)
            tooltip.set_text(f"식물 이름: {df['식물 이름'][closest_index]}")
        else:
            tooltip.set_text("")

        # 업데이트
        fig.canvas.draw_idle()


# 마우스 모션 연결
fig.canvas.mpl_connect('motion_notify_event', on_move)

# 축 레이블 설정
ax.set_xlabel('MDS Dimension 1', fontsize=12)
ax.set_ylabel('MDS Dimension 2', fontsize=12)
ax.set_zlabel('MDS Dimension 3', fontsize=12)
plt.title('3D MDS Visualization with Tooltip', fontsize=16, weight='bold')

plt.show()
