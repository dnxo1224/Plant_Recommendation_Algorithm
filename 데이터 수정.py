import pandas as pd
df = pd.read_csv('식물 특징 for 시각화_수정본정형.csv', encoding= 'euc-kr')
df['식물 이름'] = df['식물 이름'].astype(str) + df['생육형태'].astype(str) + df['꽃'].astype(str)
df.to_csv('식물 특징 for 시각화_수정본정형v2.csv', index=False, encoding = 'euc-kr')