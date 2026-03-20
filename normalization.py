import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean
from sklearn.preprocessing import MinMaxScaler

# CSV 파일 불러오기
df = pd.read_csv('식물별 특징_수정전.csv', encoding='euc-kr')

# 특성 벡터 추출 (이름 열은 제외)
flower_vectors = df.drop('이름', axis=1).values

# 꽃 이름 리스트
flower_names = df['이름'].values

# 사용자가 선택한 꽃 (예: 꽃 1)
selected_flower = flower_vectors[0].reshape(1, -1)

# 코사인 유사도 계산
cosine_sim = cosine_similarity(selected_flower, flower_vectors)

# 유클리드 거리 계산
euclidean_distances = [euclidean(selected_flower.flatten(), flower) for flower in flower_vectors]

# 코사인 유사도는 값이 클수록 좋고, 유클리드 거리는 값이 작을수록 좋으므로
# 유클리드 거리는 최소화하려고 반대로 변환
# 유클리드 거리와 코사인 유사도를 같은 범위로 정규화
scaler = MinMaxScaler()

# 코사인 유사도 정규화 (값이 클수록 좋음)
normalized_cosine_sim = scaler.fit_transform(cosine_sim.T).flatten()

# 유클리드 거리 정규화 (값이 작을수록 좋으므로 반대로 변환)
normalized_euclidean_dist = scaler.fit_transform(np.array(euclidean_distances).reshape(-1, 1)).flatten()
inverted_euclidean_dist = 1 - normalized_euclidean_dist  # 값이 작을수록 유사한 것을 표현하기 위해 1에서 뺌

# 종합 지표 계산 (코사인 유사도와 반전된 유클리드 거리의 평균)
combined_score = (normalized_cosine_sim + inverted_euclidean_dist) / 2

# 출력
print("종합 유사도 점수:")
for i, score in enumerate(combined_score):
    print(f"당신이 고른 {flower_names[0]}와 {flower_names[i]}와의 종합 점수: {score:.2f}")
