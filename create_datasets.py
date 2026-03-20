import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 创建模拟的时间序列数据
def create_synthetic_data(start_date, periods):
    dates = [start_date + timedelta(hours=i) for i in range(periods)]
    
    # 生成多个特征列和目标列
    data = {
        'date': dates,
        'HUFL': np.random.randn(periods).cumsum() + 50,
        'HULL': np.random.randn(periods).cumsum() + 40,
        'MUFL': np.random.randn(periods).cumsum() + 45,
        'MULL': np.random.randn(periods).cumsum() + 35,
        'LUFL': np.random.randn(periods).cumsum() + 30,
        'LULL': np.random.randn(periods).cumsum() + 25,
        'OT': np.random.randn(periods).cumsum() + 60  # 目标列
    }
    
    df = pd.DataFrame(data)
    return df

# 生成训练集和测试集
start_date = datetime(2023, 1, 1)
train_data = create_synthetic_data(start_date, 2000)  # 2000小时数据
test_data = create_synthetic_data(start_date + timedelta(hours=2000), 500)  # 500小时测试数据

# 保存为CSV文件
train_data.to_csv('./data/train.csv', index=False)
test_data.to_csv('./data/test.csv', index=False)

print("数据集创建成功:")
print(f"训练集: ./data/train.csv, 形状: {train_data.shape}")
print(f"测试集: ./data/test.csv, 形状: {test_data.shape}")
print("\n训练集前5行:")
print(train_data.head())
