import pandas as pd
import numpy as np
from scipy.spatial.distance import euclidean
import seaborn as sns
import matplotlib.pyplot as plt

# CSV 파일 불러오기 (예: 'plant_data.csv')
df = pd.read_csv('식물 특징 for 시각화_정형.csv', encoding='euc-kr')

# 각 열에 대해 유클리드 거리 계산 (관리 요구도, 분류 코드명, 생육형태, 꽃, 광요구도)
columns_to_compare = ['관리 요구도', '분류 코드명', '생육형태', '꽃', '광요구도']

plt.rc('font', family= 'AppleGothic')

# 유클리드 거리 계산 함수
def calculate_euclidean_distances(column_name):
    data = df[column_name].values  # 열 데이터를 1D 배열로 변환
    num_samples = len(data)

    # 유클리드 거리 행렬 초기화
    distances = np.zeros((num_samples, num_samples))

    # 두 데이터 포인트 사이의 유클리드 거리 계산
    for i in range(num_samples):
        for j in range(num_samples):
            distances[i, j] = euclidean([data[i]], [data[j]])  # 각 데이터 간 유클리드 거리 계산

    return distances


# 유클리드 거리 계산 결과를 저장할 딕셔너리
distance_matrices = {}

# 각 컬럼에 대해 유클리드 거리 계산
for col in columns_to_compare:
    distance_matrices[col] = calculate_euclidean_distances(col)

# 히트맵 시각화
fig, axes = plt.subplots(1, len(columns_to_compare), figsize=(20, 5))

for i, col in enumerate(columns_to_compare):
    sns.heatmap(distance_matrices[col], ax=axes[i], cmap="YlGnBu", cbar=True)
    axes[i].set_title(f'{col} - 유클리드 거리')

plt.tight_layout()
plt.show()
