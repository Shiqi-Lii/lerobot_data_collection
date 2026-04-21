import numpy as np
import pandas as pd

# a = np.load("/home/luzz/xiaomi-robotics-0/robdata_recorder_ws_2.0/src/data_lerobot/episodes/ep_000002/timestamps.npy")
# df = pd.DataFrame(a)
# print(a.shape)
# print(a.dtype)
# # print(a[260:270])
# print(df.iloc[280:290])
# print(np.diff(a[260:270]))

df = pd.read_parquet("/home/luzz/xiaomi-robotics-0/robdata_recorder_ws_2.0/src/data_lerobot/data/chunk-000/file-000.parquet")
print(df.head())
print(df.shape)
print(df.columns.tolist())
