"""
数据集分析脚本 - 分析已下载的数据集特征
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

DATASET_DIR = r"l:\AI\Trae\Time-Series-Library-0319-Doubao\dataset"

def analyze_csv_dataset(filename):
    """分析CSV格式数据集"""
    filepath = os.path.join(DATASET_DIR, filename)
    df = pd.read_csv(filepath)
    
    print(f"\n{'='*60}")
    print(f"数据集: {filename}")
    print(f"{'='*60}")
    print(f"形状: {df.shape}")
    print(f"列数: {len(df.columns)}")
    print(f"行数: {len(df)}")
    
    # 检查是否有日期列
    if 'date' in df.columns:
        print(f"\n时间范围:")
        print(f"  开始: {df['date'].iloc[0]}")
        print(f"  结束: {df['date'].iloc[-1]}")
        
        # 尝试计算时间间隔
        try:
            dates = pd.to_datetime(df['date'])
            time_diff = dates.diff().dropna()
            most_common_interval = time_diff.mode()[0] if len(time_diff.mode()) > 0 else '未知'
            print(f"  采样间隔: {most_common_interval}")
        except:
            pass
    
    # 数值列统计
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(f"\n数值列统计:")
        print(f"  数值列数量: {len(numeric_cols)}")
        print(f"  数值列名: {list(numeric_cols[:10])}{'...' if len(numeric_cols) > 10 else ''}")
        
        # 基本统计信息
        stats = df[numeric_cols].describe()
        print(f"\n  基本统计:")
        print(f"    均值范围: [{stats.loc['mean'].min():.4f}, {stats.loc['mean'].max():.4f}]")
        print(f"    标准差范围: [{stats.loc['std'].min():.4f}, {stats.loc['std'].max():.4f}]")
        print(f"    最小值范围: [{stats.loc['min'].min():.4f}, {stats.loc['min'].max():.4f}]")
        print(f"    最大值范围: [{stats.loc['max'].min():.4f}, {stats.loc['max'].max():.4f}]")
        
        # 缺失值检查
        missing = df[numeric_cols].isnull().sum().sum()
        if missing > 0:
            print(f"    缺失值: {missing} ({missing/(len(df)*len(numeric_cols))*100:.2f}%)")
        else:
            print(f"    缺失值: 无")
    
    return df

def analyze_npy_dataset(dirname, files):
    """分析NPY格式数据集"""
    print(f"\n{'='*60}")
    print(f"数据集: {dirname}")
    print(f"{'='*60}")
    
    dirpath = os.path.join(DATASET_DIR, dirname)
    
    for f in files:
        filepath = os.path.join(dirpath, f)
        data = np.load(filepath)
        print(f"\n文件: {f}")
        print(f"  形状: {data.shape}")
        print(f"  数据类型: {data.dtype}")
        
        if np.issubdtype(data.dtype, np.number):
            print(f"  最小值: {np.min(data):.4f}")
            print(f"  最大值: {np.max(data):.4f}")
            print(f"  均值: {np.mean(data):.4f}")
            print(f"  标准差: {np.std(data):.4f}")
            
            # 检查缺失值
            if np.issubdtype(data.dtype, np.floating):
                missing = np.isnan(data).sum()
                if missing > 0:
                    print(f"  缺失值(NaN): {missing} ({missing/data.size*100:.2f}%)")

def analyze_anomaly_csv_dataset(dirname, files):
    """分析异常检测CSV数据集"""
    print(f"\n{'='*60}")
    print(f"数据集: {dirname}")
    print(f"{'='*60}")
    
    dirpath = os.path.join(DATASET_DIR, dirname)
    
    for f in files:
        filepath = os.path.join(dirpath, f)
        df = pd.read_csv(filepath)
        print(f"\n文件: {f}")
        print(f"  形状: {df.shape}")
        
        # 检查标签列
        if 'label' in f.lower() or 'label' in df.columns:
            if 'label' in df.columns:
                label_col = 'label'
            else:
                label_col = df.columns[-1]
            
            unique_labels = df[label_col].unique()
            print(f"  标签列: {label_col}")
            print(f"  标签值: {unique_labels}")
            if len(unique_labels) <= 10:
                for label in unique_labels:
                    count = (df[label_col] == label).sum()
                    print(f"    {label}: {count} ({count/len(df)*100:.2f}%)")

def main():
    print("="*60)
    print("Time-Series-Library 数据集分析")
    print(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # 1. 分析ETT系列数据集
    print("\n\n" + "="*60)
    print("一、ETT系列数据集 (电力变压器温度)")
    print("="*60)
    for f in ['ETTh1.csv', 'ETTh2.csv', 'ETTm1.csv', 'ETTm2.csv']:
        analyze_csv_dataset(f)
    
    # 2. 分析其他预测数据集
    print("\n\n" + "="*60)
    print("二、其他预测数据集")
    print("="*60)
    for f in ['exchange_rate.csv', 'national_illness.csv', 'traffic.csv', 'weather.csv']:
        analyze_csv_dataset(f)
    
    # 3. 分析异常检测数据集 - CSV格式
    print("\n\n" + "="*60)
    print("三、异常检测数据集 (CSV格式)")
    print("="*60)
    analyze_anomaly_csv_dataset("PSM", ["train.csv", "test.csv", "test_label.csv"])
    analyze_anomaly_csv_dataset("SWAT", ["swat_train2.csv", "swat2.csv"])
    
    # 4. 分析异常检测数据集 - NPY格式
    print("\n\n" + "="*60)
    print("四、异常检测数据集 (NPY格式)")
    print("="*60)
    analyze_npy_dataset("MSL", ["MSL_train.npy", "MSL_test.npy", "MSL_test_label.npy"])
    analyze_npy_dataset("SMAP", ["SMAP_train.npy", "SMAP_test.npy", "SMAP_test_label.npy"])
    analyze_npy_dataset("SMD", ["SMD_train.npy", "SMD_test.npy", "SMD_test_label.npy"])
    
    # 5. 数据集总结
    print("\n\n" + "="*60)
    print("五、数据集总结")
    print("="*60)
    
    datasets_summary = {
        "ETTh1": {"类型": "长序列预测", "样本": 17420, "特征": 7, "粒度": "1小时"},
        "ETTh2": {"类型": "长序列预测", "样本": 17420, "特征": 7, "粒度": "1小时"},
        "ETTm1": {"类型": "长序列预测", "样本": 69680, "特征": 7, "粒度": "15分钟"},
        "ETTm2": {"类型": "长序列预测", "样本": 69680, "特征": 7, "粒度": "15分钟"},
        "exchange_rate": {"类型": "长序列预测", "样本": 7588, "特征": 8, "粒度": "1天"},
        "national_illness": {"类型": "长序列预测", "样本": 966, "特征": 7, "粒度": "1周"},
        "traffic": {"类型": "长序列预测", "样本": 17544, "特征": 862, "粒度": "1小时"},
        "weather": {"类型": "长序列预测", "样本": 52696, "特征": 21, "粒度": "10分钟"},
        "PSM": {"类型": "异常检测", "训练": 132481, "测试": 87841, "特征": 25},
        "SWAT": {"类型": "异常检测", "训练": 495000, "测试": 449919, "特征": 51},
        "MSL": {"类型": "异常检测", "训练": 58317, "测试": 73729, "特征": 55},
        "SMAP": {"类型": "异常检测", "训练": 135183, "测试": 427617, "特征": 25},
        "SMD": {"类型": "异常检测", "训练": 708405, "测试": 708420, "特征": 38},
    }
    
    print("\n数据集概览表:")
    print(f"{'数据集':<20} {'类型':<12} {'训练样本':<12} {'测试样本':<12} {'特征数':<8} {'时间粒度'}")
    print("-" * 80)
    for name, info in datasets_summary.items():
        if info["类型"] == "长序列预测":
            print(f"{name:<20} {info['类型']:<12} {info['样本']:<12} {'-':<12} {info['特征']:<8} {info['粒度']}")
        else:
            print(f"{name:<20} {info['类型']:<12} {info['训练']:<12} {info['测试']:<12} {info['特征']:<8} {'-'}")
    
    print("\n" + "="*60)
    print("分析完成!")
    print("="*60)

if __name__ == "__main__":
    main()
