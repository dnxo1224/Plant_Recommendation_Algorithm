import pandas as pd
plant_data = pd.read_csv('식물 특징 for 시각화_오류수정.csv', encoding= 'euc-kr')
def expand_rows(df, column):
    # Split the column on comma, creating a list for each cell
    df[column] = df[column].fillna('').astype(str).apply(lambda x: x.split(','))

    # Explode the DataFrame based on the list in the specified column, creating new rows
    df = df.explode(column)

    # Remove any empty strings that might have been created from NaN values
    df = df[df[column] != '']
    df['꽃'] = df['꽃'].fillna(0)
    return df


# Apply the function to both '생육형태' and '꽃' columns
expanded_data = expand_rows(plant_data.copy(), '생육형태')
expanded_data = expand_rows(expanded_data, '꽃')

print(expanded_data.head(10))

expanded_data.to_csv('식물 특징 for 시각화_수정본정형.csv', index=False, encoding = 'euc-kr')