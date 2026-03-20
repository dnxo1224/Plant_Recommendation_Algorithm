# Plant Recommendation (식물 추천 시스템)

실내정원용 식물의 특성 데이터를 기반으로, 사용자가 선택한 식물과 유사한 식물을 추천하는 프로젝트입니다.

## 주요 기능

- **유사도 계산**: 코사인 유사도와 유클리드 거리를 결합한 종합 유사도 점수 산출
- **데이터 정형화**: 식물 특성 CSV 데이터의 전처리 및 정형화
- **시각화**: MDS(다차원 척도법)를 활용한 2D/3D 식물 유사도 시각화

## 파일 구성

| 파일 | 설명 |
|------|------|
| `similarity_test.py` | 코사인 유사도 및 유클리드 거리 계산 테스트 |
| `normalization.py` | 코사인 유사도 + 유클리드 거리 정규화 후 종합 유사도 점수 계산 |
| `similarity_with_csv.py` | CSV 데이터 기반 유사도 계산 및 유사 식물 추천 |
| `visualize.py` ~ `visualize_v6.py` | MDS 기반 식물 유사도 시각화 (2D/3D, 버전별 개선) |
| `make_vector_csv.py` | 웹 크롤링을 통한 식물 특성 벡터 CSV 생성 |
| `데이터 수정.py` | 식물 이름에 생육형태/꽃 정보를 결합하는 데이터 수정 |
| `데이터 정형.py` | CSV 데이터의 다중 값 컬럼(생육형태, 꽃)을 행 단위로 분리하여 정형화 |

## 사용 기술

- **Python 3**
- **pandas** - 데이터 처리
- **numpy** - 수치 연산
- **scikit-learn** - 코사인 유사도, MinMaxScaler, MDS
- **scipy** - 유클리드 거리 계산
- **matplotlib / seaborn** - 시각화
- **koreanize_matplotlib** - 한글 폰트 지원
- **BeautifulSoup / lxml** - 웹 크롤링

## 분석에 사용되는 식물 특성

- 관리 요구도
- 분류 코드명
- 생육형태
- 꽃
- 광요구도
