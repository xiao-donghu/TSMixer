import pandas as pd
def create_complete_sequence(df, full_df):
    # 将 full_df 左连接到 df
    merged_df = pd.merge(full_df, df, on='window_start', how='left')
    merged_df['kk_flow'].fillna(0, inplace=True)
    return merged_df
