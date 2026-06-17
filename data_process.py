import pandas as pd
import numpy as np
import os
from datetime import datetime

# 载入并清洗数据
def load_and_clean(filepath):
    column_names = [
        'DateTime', 'Global_active_power', 'Global_reactive_power', 'Voltage',
        'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3',
        'RR', 'NBJRR1', 'NBJRR5', 'NBJRR10', 'NBJBROU'
    ]
    df = pd.read_csv(
        filepath,
        names=column_names,
        header=0 if 'train' in filepath else None, # 测试集没有表头，需要指定
        low_memory=False, # 处理大文件时避免内存问题
        index_col=['DateTime'] # 将 DateTime 列设置为索引
    )
    df.index = pd.to_datetime(df.index) # 转换索引为日期时间格式
    df.replace('?', np.nan, inplace=True) # 替换缺失值标记

    # 填充缺失值
    df = df.fillna(df.shift(1440)) # 用前一天的数据填充
    df = df.fillna(df.shift(2880)) # 用两天前的数据填充
    df = df.fillna(df.shift(-1440)) # 用后一天的数据填充
    df = df.fillna(df.shift(-2880)) # 用两天后数据填充

    # 统一数据类型为float
    for col in df.columns:
        df[col] = df[col].astype('float32')

    df['RR'] = df['RR'] / 10 # 单位变换

    # 计算剩余电量
    sub_metering_remainder = (df['Global_active_power'] * 1000 / 60) - (df['Sub_metering_1'] + df['Sub_metering_2'] + df['Sub_metering_3'])
    index_of_sub_metering_3 = df.columns.get_loc('Sub_metering_3')
    df.insert(index_of_sub_metering_3 + 1, 'Sub_metering_remainder', sub_metering_remainder)

    return df



# 数据按日聚合
def aggregate_daily(df):
    daily = pd.DataFrame()

    # 取总和
    for col in ["Global_active_power", "Global_reactive_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_remainder"]:
        daily[col] = df[col].resample("D").sum()

    # 取平均值
    for col in ["Voltage", "Global_intensity"]:
        daily[col] = df[col].resample("D").mean()

    # 取当日第一个值
    for col in ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]:
        daily[col] = df[col].resample("D").first()

    return daily


if __name__ == "__main__":
    # 载入数据并清洗
    train_df = load_and_clean("data/train.csv")
    test_df = load_and_clean("data/test.csv")

    # 按日聚合
    train_daily = aggregate_daily(train_df)
    test_daily = aggregate_daily(test_df)

    # 保存数据
    train_daily.to_csv("data/train_daily.csv")
    test_daily.to_csv("data/test_daily.csv")