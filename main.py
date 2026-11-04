#=====================================================================
#OIL AND GAS PRODUCTION FORECASTING
#Data Exploration And Missing Values Exploration
#=====================================================================

#---------------------------------------------------------------------
#1.Import Required Libraries
#---------------------------------------------------------------------


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#----------------------------------------------------------------------
#2.Load the Data Set
#----------------------------------------------------------------------

#Load the volve production dataset from excell
df=pd.read_excel("data/raw/Volve production data.xlsx")

#----------------------------------------------------------------------
#3.Initial Data Exploration
#----------------------------------------------------------------------

#Display first 5 rows of the data set
print(df.head())

#Display the dataset dimensions(rows and columns)
print(df.shape)

#Display all column names
print(df.columns)

#Display data set information and data types
print(df.info())


#-----------------------------------------------------------------------
#4.Missing Value Analysis
#-----------------------------------------------------------------------

#Calculate the number of missing values in each column
missing_values=df.isnull().sum()
print(missing_values)

#Calculate the percentage of missing values for each column
missing_percentage=(df.isnull().sum()/len(df))*100
print(missing_percentage)

#-----------------------------------------------------------------------
#5.Well Type Distribution
#-----------------------------------------------------------------------

#Count the number of records each well type
print(df["WELL_TYPE"].value_counts())

#-----------------------------------------------------------------------
#6.Flow Kind Distribution by Well Type
#-----------------------------------------------------------------------

#Examine production and injection records for each well type
print(df.groupby("WELL_TYPE")["FLOW_KIND"].value_counts())

#-----------------------------------------------------------------------
#7.Missing Oil Production Analysis
#-----------------------------------------------------------------------

#Compare available and total oil production records
#based on well type and flow kind
print(df.groupby(["WELL_TYPE", "FLOW_KIND"])["BORE_OIL_VOL"].agg(["count","size"]))

#------------------------------------------------------------------------
#8.Investigate Unusual Well Records
#------------------------------------------------------------------------

#Identify water injection wells classified as production
wi_production=df[(df["WELL_TYPE"]=="WI")&(df["FLOW_KIND"]=="production")]

#Display detailed information about the selected results
print(
    wi_production[
        ["DATEPRD", "WELL_BORE_CODE", "BORE_OIL_VOL",
         "BORE_GAS_VOL", "BORE_WAT_VOL", "BORE_WI_VOL"]
    ].to_string(index=False)
)

#------------------------------------------------------------------------
#9.Investigate Complete History of Unusual Wells
#------------------------------------------------------------------------

#Identify all records belonging to unusual wells
unusual_well_history=df[df["WELL_BORE_CODE"].isin(wi_production["WELL_BORE_CODE"].unique())]

# Examine well type and flow kind combinations for these wells
print(
    unusual_well_history.groupby(
        ["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"]
    ).size()
)

#------------------------------------------------------------------------------------
#10.Statistical Analysis of Oil Production Across Unusual Wells
#------------------------------------------------------------------------------------

print(
    unusual_well_history.groupby(
        ["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"]
    )["BORE_OIL_VOL"].agg(["count", "mean", "min", "max"])
)


#-----------------------------------------------------------------------------------
#11.Analysis of zero Oil Production Records
#-----------------------------------------------------------------------------------
zero_oil_records=unusual_well_history[unusual_well_history["BORE_OIL_VOL"]==0]
print(zero_oil_records.groupby(["WELL_BORE_CODE", "WELL_TYPE","FLOW_KIND"]).size())


#-----------------------------------------------------------------------------------
#Examine Dates with Zero Oil Production
#-----------------------------------------------------------------------------------
print(zero_oil_records[["DATEPRD","WELL_BORE_CODE","WELL_TYPE","FLOW_KIND","BORE_OIL_VOL"]].to_string(index=False))

#------------------------------------------------------------------------------------
#13.Investigate Other production Measurements During Zero Oil Production
#------------------------------------------------------------------------------------

pd.set_option("display.max_columns", None)

print(
    zero_oil_records.groupby(
        ["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"]
    )[
        ["ON_STREAM_HRS", "BORE_GAS_VOL",
         "BORE_WAT_VOL", "BORE_WI_VOL"]
    ].agg(["count", "mean", "min", "max"])
)


#------------------------------------------------------------------------------------
#14. Investigate Operating Hours During Zero Oil Production
#------------------------------------------------------------------------------------

print(
    zero_oil_records.groupby(
        ["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"]
    )["ON_STREAM_HRS"].agg(["count", "mean", "min", "max"])
)


#-----------------------------------------------------------------------------
#15. Identify Records with Operating Hours but Zero Production
#-----------------------------------------------------------------------------

zero_oil_operating_records = zero_oil_records[
    zero_oil_records["ON_STREAM_HRS"] > 0
]

print(
    zero_oil_operating_records[
        ["DATEPRD", "WELL_BORE_CODE", "WELL_TYPE",
         "FLOW_KIND", "ON_STREAM_HRS", "BORE_OIL_VOL",
         "BORE_GAS_VOL", "BORE_WAT_VOL"]
    ].to_string(index=False)
)


#------------------------------------------------------------------------
#16. Investigate Pressure and Temperature During Zero Production
#------------------------------------------------------------------------

print(
    zero_oil_operating_records[
        ["DATEPRD", "WELL_BORE_CODE",
         "ON_STREAM_HRS",
         "AVG_DOWNHOLE_PRESSURE",
         "AVG_DOWNHOLE_TEMPERATURE",
         "AVG_WHP_P", "AVG_WHT_P"]
    ].to_string(index=False)
)


#------------------------------------------------------------------------
#17. Missing Pressure and Temperature Analysis for Unusual Wells
#------------------------------------------------------------------------

print(
    unusual_well_history[
        ["WELL_BORE_CODE",
         "AVG_DOWNHOLE_PRESSURE",
         "AVG_DOWNHOLE_TEMPERATURE",
         "AVG_WHP_P",
         "AVG_WHT_P"]
    ].isnull().sum()
)


#------------------------------------------------------------------------
#18. Missing Pressure Values by Well Type and Flow Kind
#------------------------------------------------------------------------

missing_pressure_by_well = unusual_well_history.groupby(
    ["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"]
)[
    ["AVG_DOWNHOLE_PRESSURE",
     "AVG_DOWNHOLE_TEMPERATURE",
     "AVG_WHP_P",
     "AVG_WHT_P"]
].apply(lambda x: x.isnull().sum())

print(missing_pressure_by_well.to_string())


#------------------------------------------------------------------------
#19. Missing Pressure and Temperature Percentages by Well
#------------------------------------------------------------------------

missing_percentage_by_well = unusual_well_history.groupby(
    ["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"]
)[
    ["AVG_DOWNHOLE_PRESSURE",
     "AVG_DOWNHOLE_TEMPERATURE",
     "AVG_WHP_P",
     "AVG_WHT_P"]
].apply(lambda x: (x.isnull().sum() / len(x)) * 100)

print(missing_percentage_by_well.to_string())


#------------------------------------------------------------------------
#20. Investigate Missing Downhole Pressure Measurements Over Time
#------------------------------------------------------------------------

missing_pressure_records = unusual_well_history[
    unusual_well_history["AVG_DOWNHOLE_PRESSURE"].isnull()
]

print(
    missing_pressure_records.groupby(
        ["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"]
       )["DATEPRD"].agg(["min", "max", "count"])
     )


#------------------------------------------------------------------------
#21. Statistical Analysis of Oil, Gas and Water Production
#------------------------------------------------------------------------

print(
    df.groupby(["WELL_TYPE", "FLOW_KIND"])[
        ["BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL"]
    ].agg(["count", "mean", "median", "std", "min", "max"])
)


#------------------------------------------------------------------------
#22. Statistical Distribution of Oil Production
#------------------------------------------------------------------------

oil_production = df[
    (df["WELL_TYPE"] == "OP") &
    (df["FLOW_KIND"] == "production")
]["BORE_OIL_VOL"]

print(oil_production.describe())