import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean

# 꽃의 특성 벡터
flower_vectors = np.array([
    [1, 0, 0, 1, 0, 1, 1, 0, 0],  # 꽃 1
    [0, 1, 0, 2, 0, 0, 0, 0],  # 꽃 2
    [1, 0, 1, 0, 1, 1, 1, 1],  # 꽃 3
])

# 사용자가 선택한 꽃 (예: 꽃 1)
selected_flower = flower_vectors[0].reshape(1, -1)

# 코사인 유사도 계산
cosine_sim = cosine_similarity(selected_flower, flower_vectors)

# 유사도 출력
print("코사인 유사도:")
for i, score in enumerate(cosine_sim[0]):
    print(f"꽃 {i + 1}와의 유사도: {score:.2f}")

# 사용자가 선택한 꽃 벡터 (예: 꽃 1)
selected_flower = flower_vectors[0]

# 유클리드 거리 계산
print("유클리드 거리:")
for i, flower in enumerate(flower_vectors):
    distance = euclidean(selected_flower, flower)
    print(f"꽃 {i + 1}와의 거리: {distance:.2f}")
