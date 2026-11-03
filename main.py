import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from numpy.ma.core import size

df=pd.read_excel("data/raw/Volve production data.xlsx")

print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.isnull().sum())
missing_values=(df.isnull().sum()/len(df))*100
print(missing_values)
print(df["WELL_TYPE"].value_counts())
print(df.groupby("WELL_TYPE")["FLOW_KIND"].value_counts())
print(df.groupby(["WELL_TYPE", "FLOW_KIND"])["BORE_OIL_VOL"].agg(["count","size"]))


wi_production=df[(df["WELL_TYPE"]=="WI")&(df["FLOW_KIND"]=="production")]

print(wi_production[
    ["DATEPRD", "WELL_BORE_CODE", "BORE_OIL_VOL",
     "BORE_GAS_VOL", "BORE_WAT_VOL", "BORE_WI_VOL"]
    ])



# See PyCharm help at https://www.jetbrains.com/help/pycharm/
