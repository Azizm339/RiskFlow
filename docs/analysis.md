```python
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
```


```python
PROJECT_ROOT = Path.cwd()

if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

print("Project root:", PROJECT_ROOT)
print("Dataset exists:", DATA_PATH.exists())
```

    Project root: C:\Users\user\riskflow
    Dataset exists: True
    


```python
def load_data(path, nrows=100_000, usecols=None):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(
        path,
        nrows=nrows,
        usecols=usecols
    )

    return df
```


```python
df = load_data(DATA_PATH)

display(df.head(10))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>step</th>
      <th>type</th>
      <th>amount</th>
      <th>nameOrig</th>
      <th>oldbalanceOrg</th>
      <th>newbalanceOrig</th>
      <th>nameDest</th>
      <th>oldbalanceDest</th>
      <th>newbalanceDest</th>
      <th>isFraud</th>
      <th>isFlaggedFraud</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>PAYMENT</td>
      <td>9839.64</td>
      <td>C1231006815</td>
      <td>170136.00</td>
      <td>160296.36</td>
      <td>M1979787155</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>PAYMENT</td>
      <td>1864.28</td>
      <td>C1666544295</td>
      <td>21249.00</td>
      <td>19384.72</td>
      <td>M2044282225</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1</td>
      <td>TRANSFER</td>
      <td>181.00</td>
      <td>C1305486145</td>
      <td>181.00</td>
      <td>0.00</td>
      <td>C553264065</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1</td>
      <td>CASH_OUT</td>
      <td>181.00</td>
      <td>C840083671</td>
      <td>181.00</td>
      <td>0.00</td>
      <td>C38997010</td>
      <td>21182.0</td>
      <td>0.00</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1</td>
      <td>PAYMENT</td>
      <td>11668.14</td>
      <td>C2048537720</td>
      <td>41554.00</td>
      <td>29885.86</td>
      <td>M1230701703</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>1</td>
      <td>PAYMENT</td>
      <td>7817.71</td>
      <td>C90045638</td>
      <td>53860.00</td>
      <td>46042.29</td>
      <td>M573487274</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>1</td>
      <td>PAYMENT</td>
      <td>7107.77</td>
      <td>C154988899</td>
      <td>183195.00</td>
      <td>176087.23</td>
      <td>M408069119</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>7</th>
      <td>1</td>
      <td>PAYMENT</td>
      <td>7861.64</td>
      <td>C1912850431</td>
      <td>176087.23</td>
      <td>168225.59</td>
      <td>M633326333</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>8</th>
      <td>1</td>
      <td>PAYMENT</td>
      <td>4024.36</td>
      <td>C1265012928</td>
      <td>2671.00</td>
      <td>0.00</td>
      <td>M1176932104</td>
      <td>0.0</td>
      <td>0.00</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>9</th>
      <td>1</td>
      <td>DEBIT</td>
      <td>5337.77</td>
      <td>C712410124</td>
      <td>41720.00</td>
      <td>36382.23</td>
      <td>C195600860</td>
      <td>41898.0</td>
      <td>40348.79</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>



```python
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
```

    Rows: 100000
    Columns: 11
    


```python
df.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 100000 entries, 0 to 99999
    Data columns (total 11 columns):
     #   Column          Non-Null Count   Dtype  
    ---  ------          --------------   -----  
     0   step            100000 non-null  int64  
     1   type            100000 non-null  str    
     2   amount          100000 non-null  float64
     3   nameOrig        100000 non-null  str    
     4   oldbalanceOrg   100000 non-null  float64
     5   newbalanceOrig  100000 non-null  float64
     6   nameDest        100000 non-null  str    
     7   oldbalanceDest  100000 non-null  float64
     8   newbalanceDest  100000 non-null  float64
     9   isFraud         100000 non-null  int64  
     10  isFlaggedFraud  100000 non-null  int64  
    dtypes: float64(5), int64(3), str(3)
    memory usage: 8.4 MB
    


```python
display(df.describe(include="all").T)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>unique</th>
      <th>top</th>
      <th>freq</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>step</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>8.49964</td>
      <td>1.825545</td>
      <td>1.0</td>
      <td>8.0</td>
      <td>9.0</td>
      <td>10.0</td>
      <td>10.0</td>
    </tr>
    <tr>
      <th>type</th>
      <td>100000</td>
      <td>5</td>
      <td>PAYMENT</td>
      <td>39512</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>amount</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>173602.221764</td>
      <td>344300.32009</td>
      <td>0.32</td>
      <td>9963.5625</td>
      <td>52745.52</td>
      <td>211763.15</td>
      <td>10000000.0</td>
    </tr>
    <tr>
      <th>nameOrig</th>
      <td>100000</td>
      <td>100000</td>
      <td>C1231006815</td>
      <td>1</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>oldbalanceOrg</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>877757.513394</td>
      <td>2673284.413047</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>20061.5</td>
      <td>190192.025</td>
      <td>33797391.55</td>
    </tr>
    <tr>
      <th>newbalanceOrig</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>894061.916887</td>
      <td>2711317.815613</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>214813.25</td>
      <td>34008736.98</td>
    </tr>
    <tr>
      <th>nameDest</th>
      <td>100000</td>
      <td>51551</td>
      <td>C985934102</td>
      <td>78</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>oldbalanceDest</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>880504.806219</td>
      <td>2402267.213443</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>20839.43</td>
      <td>588272.375</td>
      <td>34008736.98</td>
    </tr>
    <tr>
      <th>newbalanceDest</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1184041.424221</td>
      <td>2802349.681241</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>49909.18</td>
      <td>1058186.155</td>
      <td>38946233.02</td>
    </tr>
    <tr>
      <th>isFraud</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.00116</td>
      <td>0.034039</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>isFlaggedFraud</th>
      <td>100000.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



```python
print("Missing values:")
display(df.isna().sum())

print("Duplicate rows:")
print(df.duplicated().sum())
```

    Missing values:
    


    step              0
    type              0
    amount            0
    nameOrig          0
    oldbalanceOrg     0
    newbalanceOrig    0
    nameDest          0
    oldbalanceDest    0
    newbalanceDest    0
    isFraud           0
    isFlaggedFraud    0
    dtype: int64


    Duplicate rows:
    0
    


```python
'проверяем дополнительно неизвестные категории, отрицательные значения, распределение целевой переменной, пустые строковые значения'
```


```python
print(df["type"].value_counts(dropna=False))
```

    type
    PAYMENT     39512
    CASH_OUT    30718
    CASH_IN     20185
    TRANSFER     8597
    DEBIT         988
    Name: count, dtype: int64
    


```python
numeric_cols = df.select_dtypes(include="number").columns

display(df[numeric_cols].lt(0).sum())
```


    step              0
    amount            0
    oldbalanceOrg     0
    newbalanceOrig    0
    oldbalanceDest    0
    newbalanceDest    0
    isFraud           0
    isFlaggedFraud    0
    dtype: int64



```python
print(df["isFraud"].value_counts(dropna=False))
print(df["isFlaggedFraud"].value_counts(dropna=False))
```

    isFraud
    0    99884
    1      116
    Name: count, dtype: int64
    isFlaggedFraud
    0    100000
    Name: count, dtype: int64
    


```python
text_cols = df.select_dtypes(
    include=["object", "str"]
).columns

for col in text_cols:
    empty = df[col].astype("string").str.strip().eq("").sum()
    print(col, empty)
```

    type 0
    nameOrig 0
    nameDest 0
    


```python
fraud_counts = df["isFraud"].value_counts()

plt.figure(figsize=(8, 5))

sns.barplot(
    x=fraud_counts.index,
    y=fraud_counts.values
)

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.show()
```


    
![png](analysis-files/analysis_13_0.png)
    



```python
fraud_rate = df["isFraud"].mean() * 100

print(f"Fraud rate: {fraud_rate:.4f}%")
```

    Fraud rate: 0.1160%
    


```python
fraud_by_type = (
    df.groupby("type", observed=True)["isFraud"]
    .agg(["count", "sum", "mean"])
)

fraud_by_type["fraud_rate"] = (
    fraud_by_type["mean"] * 100
)

display(fraud_by_type)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>sum</th>
      <th>mean</th>
      <th>fraud_rate</th>
    </tr>
    <tr>
      <th>type</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>CASH_IN</th>
      <td>20185</td>
      <td>0</td>
      <td>0.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>CASH_OUT</th>
      <td>30718</td>
      <td>59</td>
      <td>0.001921</td>
      <td>0.192070</td>
    </tr>
    <tr>
      <th>DEBIT</th>
      <td>988</td>
      <td>0</td>
      <td>0.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>PAYMENT</th>
      <td>39512</td>
      <td>0</td>
      <td>0.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>TRANSFER</th>
      <td>8597</td>
      <td>57</td>
      <td>0.006630</td>
      <td>0.663022</td>
    </tr>
  </tbody>
</table>
</div>



```python
plt.figure(figsize=(10, 5))

sns.barplot(
    data=fraud_by_type.reset_index(),
    x="type",
    y="fraud_rate"
)

plt.title("Fraud Rate by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Fraud Rate (%)")

plt.show()
```


    
![png](analysis-files/analysis_16_0.png)
    


В исследуемой выборке обнаружено выраженное несоответствие между количеством обычных и мошеннических транзакций.

Legitimate transactions: 99 884 (99,884%).
Fraudulent transactions: 116 (0,116%).

Данный результат свидетельствует о сильном дисбалансе целевой переменной (isFraud).

Вывод: при дальнейшем обучении моделей необходимо учитывать дисбаланс классов. Accuracy не может выступать единственной метрикой оценки качества. Будем использовать Precision, Recall, F1-score и PR-AUC.

В ходе исследования обнаружено следующее распределение:

CASH_OUT: 59 мошеннических операций, Fraud Rate — 0,192%.
TRANSFER: 57 мошеннических операций, Fraud Rate — 0,663%.
CASH_IN, DEBIT и PAYMENT: мошеннических операций в исследуемой выборке не обнаружено.

Вывод: среди исследованных категорий TRANSFER демонстрирует наиболее высокую относительную частоту мошенничества. При этом CASH_OUT имеет немного больше мошеннических операций в абсолютном выражении.

Тип транзакции потенциально является информативным признаком для ML-модели.

Ограничение: результаты получены на первых 100 000 строк датасета и требуют проверки на полной выборке.

### 7. Transaction Amount Analysis


```python
amount_stats = (
    df.groupby("isFraud")["amount"]
    .describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99])
)

display(amount_stats)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>90%</th>
      <th>99%</th>
      <th>max</th>
    </tr>
    <tr>
      <th>isFraud</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>99884.0</td>
      <td>173174.873646</td>
      <td>3.403085e+05</td>
      <td>0.32</td>
      <td>9952.8925</td>
      <td>52759.675</td>
      <td>211702.185</td>
      <td>397390.117</td>
      <td>1.869458e+06</td>
      <td>6419835.27</td>
    </tr>
    <tr>
      <th>1</th>
      <td>116.0</td>
      <td>541578.424138</td>
      <td>1.535067e+06</td>
      <td>164.00</td>
      <td>17246.0000</td>
      <td>39077.815</td>
      <td>296154.595</td>
      <td>1125270.615</td>
      <td>9.319000e+06</td>
      <td>10000000.00</td>
    </tr>
  </tbody>
</table>
</div>



```python
df["log_amount"] = np.log1p(df["amount"])
```


```python
plt.figure(figsize=(11, 6))

sns.histplot(
    data=df,
    x="log_amount",
    hue="isFraud",
    bins=50,
    stat="density",
    common_norm=False,
    element="step"
)

plt.title("Transaction Amount Distribution by Fraud Class")
plt.xlabel("Log Transaction Amount")
plt.ylabel("Density")

plt.show()
```


    
![png](analysis-files/analysis_21_0.png)
    



```python
plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="isFraud",
    y="log_amount"
)

plt.title("Transaction Amount by Fraud Class")
plt.xlabel("Fraud")
plt.ylabel("Log Amount")

plt.show()
```


    
![png](analysis-files/analysis_22_0.png)
    


### 8. Balance Analysis

Исследуем балансы отправителей и получателей до и после транзакций.
Цель — выявить различия между мошенническими и обычными операциями,
а также обнаружить возможные закономерности движения денежных средств.


```python
balance_cols = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

balance_stats = (
    df.groupby("isFraud")[balance_cols]
    .agg(["mean", "median"])
)

display(balance_stats)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead tr th {
        text-align: left;
    }

    .dataframe thead tr:last-of-type th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="2" halign="left">oldbalanceOrg</th>
      <th colspan="2" halign="left">newbalanceOrig</th>
      <th colspan="2" halign="left">oldbalanceDest</th>
      <th colspan="2" halign="left">newbalanceDest</th>
    </tr>
    <tr>
      <th></th>
      <th>mean</th>
      <th>median</th>
      <th>mean</th>
      <th>median</th>
      <th>mean</th>
      <th>median</th>
      <th>mean</th>
      <th>median</th>
    </tr>
    <tr>
      <th>isFraud</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>878135.006244</td>
      <td>20049.235</td>
      <td>895066.460620</td>
      <td>0.0</td>
      <td>881263.347771</td>
      <td>20921.67</td>
      <td>1.184652e+06</td>
      <td>50207.84</td>
    </tr>
    <tr>
      <th>1</th>
      <td>552710.135086</td>
      <td>30521.020</td>
      <td>29080.483707</td>
      <td>0.0</td>
      <td>227348.217328</td>
      <td>0.00</td>
      <td>6.582112e+05</td>
      <td>2277.96</td>
    </tr>
  </tbody>
</table>
</div>



```python
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for col, ax in zip(balance_cols, axes.flat):

    sns.boxplot(
        data=df,
        x="isFraud",
        y=np.log1p(df[col]),
        ax=ax
    )

    ax.set_title(col)
    ax.set_xlabel("Fraud Class")
    ax.set_ylabel("Log Balance")

plt.tight_layout()
plt.show()
```


    
![png](analysis-files/analysis_25_0.png)
    



```python
fraud = df[df["isFraud"] == 1]

print(
    "Zero sender balance after transaction:",
    (fraud["newbalanceOrig"] == 0).mean() * 100
)

print(
    "Zero sender balance before transaction:",
    (fraud["oldbalanceOrg"] == 0).mean() * 100
)

print(
    "Transaction amount >= initial sender balance:",
    (fraud["amount"] >= fraud["oldbalanceOrg"]).mean() * 100
)
```

    Zero sender balance after transaction: 98.27586206896551
    Zero sender balance before transaction: 3.4482758620689653
    Transaction amount >= initial sender balance: 98.27586206896551
    


```python
zero_balance_stats = (
    df.groupby("isFraud")[
        ["oldbalanceOrg", "newbalanceOrig",
         "oldbalanceDest", "newbalanceDest"]
    ]
    .agg(lambda x: (x == 0).mean() * 100)
)

display(zero_balance_stats)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>oldbalanceOrg</th>
      <th>newbalanceOrig</th>
      <th>oldbalanceDest</th>
      <th>newbalanceDest</th>
    </tr>
    <tr>
      <th>isFraud</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>31.286292</td>
      <td>51.782067</td>
      <td>45.679989</td>
      <td>46.464899</td>
    </tr>
    <tr>
      <th>1</th>
      <td>3.448276</td>
      <td>98.275862</td>
      <td>65.517241</td>
      <td>50.000000</td>
    </tr>
  </tbody>
</table>
</div>



```python
display(
    df.groupby(["type", "isFraud"], observed=True)
    .agg(
        transactions=("amount", "count"),
        zero_sender_after=(
            "newbalanceOrig",
            lambda x: (x == 0).mean() * 100
        )
    )
)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>transactions</th>
      <th>zero_sender_after</th>
    </tr>
    <tr>
      <th>type</th>
      <th>isFraud</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>CASH_IN</th>
      <th>0</th>
      <td>20185</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">CASH_OUT</th>
      <th>0</th>
      <td>30659</td>
      <td>87.243550</td>
    </tr>
    <tr>
      <th>1</th>
      <td>59</td>
      <td>100.000000</td>
    </tr>
    <tr>
      <th>DEBIT</th>
      <th>0</th>
      <td>988</td>
      <td>21.052632</td>
    </tr>
    <tr>
      <th>PAYMENT</th>
      <th>0</th>
      <td>39512</td>
      <td>42.220085</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">TRANSFER</th>
      <th>0</th>
      <td>8540</td>
      <td>94.660422</td>
    </tr>
    <tr>
      <th>1</th>
      <td>57</td>
      <td>96.491228</td>
    </tr>
  </tbody>
</table>
</div>


#### 8.1. Zero Sender Balance Analysis

В ходе исследования было обнаружено, что нулевой баланс отправителя после транзакции характерен как для мошеннических, так и для обычных операций.

При сравнении внутри типов транзакций получены следующие результаты:

- CASH_OUT: 100% мошеннических и 87,24% обычных операций заканчиваются нулевым балансом отправителя.
- TRANSFER: 96,49% мошеннических и 94,66% обычных операций заканчиваются нулевым балансом отправителя.

**Вывод:** обнуление баланса отправителя само по себе не является надёжным индикатором мошенничества. Значительная часть закономерности объясняется особенностями типов транзакций.

Для дальнейшего Feature Engineering необходимо исследовать дополнительные характеристики движения денежных средств, используя только информацию, доступную до исполнения операции.

#### 8.2. Проверка балансов при переводе

Совпадает ли изменение баланса каждой стороны с суммой перевода?
Разберём одну операцию `TRANSFER`.

Ожидаемый остаток у отправителя — баланс до перевода минус сумма.
У получателя — баланс до перевода плюс сумма.

Невязка = ожидаемый остаток − остаток, записанный в данных.
Если невязка равна нулю, расчёт совпал с записью.


```python
transfer = df.loc[df["type"] == "TRANSFER"].iloc[0]
amount = transfer["amount"]

print(f"Сумма перевода: {amount:,.2f}")

balances = pd.DataFrame({
    "Участник": ["Отправитель", "Получатель"],
    "До перевода": [transfer["oldbalanceOrg"], transfer["oldbalanceDest"]],
    "Ожидаем после": [
        transfer["oldbalanceOrg"] - amount,
        transfer["oldbalanceDest"] + amount,
    ],
    "По данным после": [transfer["newbalanceOrig"], transfer["newbalanceDest"]],
})

balances["Невязка"] = balances["Ожидаем после"] - balances["По данным после"]
display(balances.round(2))
```

    Сумма перевода: 181.00
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Участник</th>
      <th>До перевода</th>
      <th>Ожидаем после</th>
      <th>По данным после</th>
      <th>Невязка</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Отправитель</td>
      <td>181.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Получатель</td>
      <td>0.0</td>
      <td>181.0</td>
      <td>0.0</td>
      <td>181.0</td>
    </tr>
  </tbody>
</table>
</div>


При переводе на 181 баланс отправителя снизился со 181 до 0, как и ожидалось.
У получателя до и после перевода записан 0. Мы ожидали остаток 181,
поэтому невязка у получателя составила 181.

Одна операция показывает, как выглядит расхождение. Чтобы понять, связано ли
оно с мошенничеством, сравним долю переводов с ненулевой невязкой получателя
в двух группах: среди обычных и среди мошеннических `TRANSFER`.


```python
transfers = df.loc[df["type"] == "TRANSFER"].copy()

transfers["dest_error"] = (
    transfers["oldbalanceDest"] + transfers["amount"] - transfers["newbalanceDest"]
).round(2)

transfers["has_dest_error"] = transfers["dest_error"] != 0

summary = transfers.groupby("isFraud").agg(
    переводов=("has_dest_error", "size"),
    с_невязкой=("has_dest_error", "sum"),
)

summary["доля_с_невязкой_%"] = (
    100 * summary["с_невязкой"] / summary["переводов"]
).round(2)

display(summary)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>переводов</th>
      <th>с_невязкой</th>
      <th>доля_с_невязкой_%</th>
    </tr>
    <tr>
      <th>isFraud</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>8540</td>
      <td>7002</td>
      <td>81.99</td>
    </tr>
    <tr>
      <th>1</th>
      <td>57</td>
      <td>57</td>
      <td>100.00</td>
    </tr>
  </tbody>
</table>
</div>


**Вывод по переводам TRANSFER.** В исследуемой выборке невязка баланса
получателя встретилась у 57 из 57 мошеннических переводов (100%)
и у 7 002 из 8 540 обычных (81,99%).

Если отправлять на проверку каждый перевод с такой невязкой, в очередь
попадут 7 059 операций. Только 57 из них помечены как мошеннические (0,81%).
Кроме того, для расчёта нужен баланс после перевода, поэтому такую проверку
можно использовать только после проведения операции.

**Вывод по невязке баланса получателя.** В первых 100 000 строках PaySim
невязка обнаружена у 7 002 из 8 540 обычных переводов (81,99%)
и у всех 57 мошеннических переводов (100%).

Если отправлять на проверку каждый `TRANSFER` с такой невязкой, в очередь
попадут 7 059 переводов. Из них 57 помечены как мошеннические.
Precision правила на этой выборке составляет 57 / 7 059 ≈ 0,81%.

Для расчёта нужен баланс получателя после перевода. Поэтому невязку
можно исследовать при посттранзакционном контроле. В момент принятия
решения о проведении перевода этот показатель ещё недоступен.

### 9. Temporal Analysis

#### 9.1. Временной охват выборки

Определим диапазон `step`, проверим пропуски и посчитаем число транзакций
на каждом наблюдаемом шаге. На этом этапе используем `step` как номер
шага симуляции. Перед интерпретацией в часах или сутках сверим единицу
времени с описанием PaySim.

Все результаты относятся к первым 100 000 строкам датасета.


```python
step_counts = df["step"].value_counts().sort_index()

print("Тип данных step:", df["step"].dtype)
print("Строк без значения step:", df["step"].isna().sum())
print("Первый и последний наблюдаемые шаги:", step_counts.index.min(), step_counts.index.max())
print("Количество разных шагов:", len(step_counts))

display(step_counts.rename("transactions").to_frame())
```

    Тип данных step: int64
    Строк без значения step: 0
    Первый и последний наблюдаемые шаги: 1 10
    Количество разных шагов: 10
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>transactions</th>
    </tr>
    <tr>
      <th>step</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>2708</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1014</td>
    </tr>
    <tr>
      <th>3</th>
      <td>552</td>
    </tr>
    <tr>
      <th>4</th>
      <td>565</td>
    </tr>
    <tr>
      <th>5</th>
      <td>665</td>
    </tr>
    <tr>
      <th>6</th>
      <td>1660</td>
    </tr>
    <tr>
      <th>7</th>
      <td>6837</td>
    </tr>
    <tr>
      <th>8</th>
      <td>21097</td>
    </tr>
    <tr>
      <th>9</th>
      <td>37628</td>
    </tr>
    <tr>
      <th>10</th>
      <td>27274</td>
    </tr>
  </tbody>
</table>
</div>


#### 9.2. Количество транзакций по часам симуляции

В выборке представлены шаги с 1 по 10 без пропусков. Каждый шаг соответствует
одному часу симуляции. Сравним количество операций всех типов по часам.
Последний час может быть представлен частично, поскольку мы загрузили
только первые 100 000 строк.


```python
ax = step_counts.plot.bar(figsize=(9, 4), rot=0, color="steelblue")

ax.set_title("Количество транзакций по часам симуляции")
ax.set_xlabel("Час симуляции (step)")
ax.set_ylabel("Количество транзакций")

plt.tight_layout()
plt.show()
```


    
![png](analysis-files/analysis_39_0.png)
    


#### 9.3. Мошеннические операции по часам

Сравним общее число операций, число мошеннических операций и их долю
в каждом часе симуляции.


```python
fraud_by_step = (
    df.groupby("step")["isFraud"]
    .agg(transactions="size", fraud_count="sum")
)

fraud_by_step["fraud_rate_pct"] = (
    100 * fraud_by_step["fraud_count"] / fraud_by_step["transactions"]
).round(2)

display(fraud_by_step)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>transactions</th>
      <th>fraud_count</th>
      <th>fraud_rate_pct</th>
    </tr>
    <tr>
      <th>step</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>2708</td>
      <td>16</td>
      <td>0.59</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1014</td>
      <td>8</td>
      <td>0.79</td>
    </tr>
    <tr>
      <th>3</th>
      <td>552</td>
      <td>4</td>
      <td>0.72</td>
    </tr>
    <tr>
      <th>4</th>
      <td>565</td>
      <td>10</td>
      <td>1.77</td>
    </tr>
    <tr>
      <th>5</th>
      <td>665</td>
      <td>6</td>
      <td>0.90</td>
    </tr>
    <tr>
      <th>6</th>
      <td>1660</td>
      <td>22</td>
      <td>1.33</td>
    </tr>
    <tr>
      <th>7</th>
      <td>6837</td>
      <td>12</td>
      <td>0.18</td>
    </tr>
    <tr>
      <th>8</th>
      <td>21097</td>
      <td>12</td>
      <td>0.06</td>
    </tr>
    <tr>
      <th>9</th>
      <td>37628</td>
      <td>19</td>
      <td>0.05</td>
    </tr>
    <tr>
      <th>10</th>
      <td>27274</td>
      <td>7</td>
      <td>0.03</td>
    </tr>
  </tbody>
</table>
</div>



```python

```

#### 9.4. Temporal Analysis по всему датасету

Исследуем, когда в симуляции меняются объём операций, число случаев мошенничества и их доля. Для временного анализа используем весь CSV. Наблюдения о суммах и балансах в итоговом разделе относятся к первым 100 000 строкам.

##### Охват данных

Каждая строка описывает одну операцию, а `step` обозначает час от начала симуляции. Проверим диапазон, полноту шагов и меток до агрегации. [Описание PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1)


```python
from pathlib import Path
import pandas as pd

data_path = DATA_PATH
temporal = pd.read_csv(data_path, usecols=["step", "type", "isFraud"],
                       dtype={"type": "category", "isFraud": "int8"})
assert temporal.notna().all().all()
assert temporal["isFraud"].isin([0, 1]).all()
steps = temporal["step"]
print(f"{len(temporal):,} операций. Шаги {steps.min()}–{steps.max()}.")
print("Пропущенных номеров шагов:", steps.max() - steps.min() + 1 - steps.nunique())
```

    6,362,620 операций. Шаги 1–743.
    Пропущенных номеров шагов: 0
    

##### Нагрузка и мошенничество по часам

Каждый шаг содержит разное число операций. Поэтому для каждого часа считаем три величины: размер группы, сумму бинарных меток и процент мошеннических операций. Таблица содержит все часы; для компактности pandas показывает начало и конец.


```python
hourly = temporal.groupby("step")["isFraud"].agg(transactions="size", fraud_count="sum")
hourly["fraud_rate_pct"] = 100 * hourly["fraud_count"] / hourly["transactions"]
display(hourly.round(3))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>transactions</th>
      <th>fraud_count</th>
      <th>fraud_rate_pct</th>
    </tr>
    <tr>
      <th>step</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>2708</td>
      <td>16</td>
      <td>0.024</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1014</td>
      <td>8</td>
      <td>0.032</td>
    </tr>
    <tr>
      <th>3</th>
      <td>552</td>
      <td>4</td>
      <td>-0.203</td>
    </tr>
    <tr>
      <th>4</th>
      <td>565</td>
      <td>10</td>
      <td>-0.042</td>
    </tr>
    <tr>
      <th>5</th>
      <td>665</td>
      <td>6</td>
      <td>0.132</td>
    </tr>
    <tr>
      <th>6</th>
      <td>1660</td>
      <td>22</td>
      <td>-0.063</td>
    </tr>
    <tr>
      <th>7</th>
      <td>6837</td>
      <td>12</td>
      <td>-0.012</td>
    </tr>
    <tr>
      <th>8</th>
      <td>21097</td>
      <td>12</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>9</th>
      <td>37628</td>
      <td>19</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>10</th>
      <td>35991</td>
      <td>11</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>11</th>
      <td>37241</td>
      <td>7</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>12</th>
      <td>36153</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>13</th>
      <td>37515</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>14</th>
      <td>41485</td>
      <td>12</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>15</th>
      <td>44609</td>
      <td>20</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>16</th>
      <td>42471</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>17</th>
      <td>43361</td>
      <td>7</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>18</th>
      <td>49579</td>
      <td>16</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>19</th>
      <td>51352</td>
      <td>11</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>20</th>
      <td>40625</td>
      <td>4</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>21</th>
      <td>19152</td>
      <td>5</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>22</th>
      <td>12635</td>
      <td>23</td>
      <td>-0.000</td>
    </tr>
    <tr>
      <th>23</th>
      <td>6144</td>
      <td>2</td>
      <td>-0.009</td>
    </tr>
    <tr>
      <th>24</th>
      <td>3216</td>
      <td>6</td>
      <td>0.027</td>
    </tr>
    <tr>
      <th>25</th>
      <td>1598</td>
      <td>18</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>26</th>
      <td>440</td>
      <td>12</td>
      <td>-0.182</td>
    </tr>
    <tr>
      <th>27</th>
      <td>41</td>
      <td>8</td>
      <td>0.780</td>
    </tr>
    <tr>
      <th>28</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>29</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>30</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>31</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>32</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>33</th>
      <td>23616</td>
      <td>12</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>34</th>
      <td>30904</td>
      <td>22</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>35</th>
      <td>29157</td>
      <td>15</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>36</th>
      <td>39774</td>
      <td>19</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>37</th>
      <td>34000</td>
      <td>13</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>38</th>
      <td>31453</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>39</th>
      <td>23391</td>
      <td>12</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>40</th>
      <td>34270</td>
      <td>14</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>41</th>
      <td>36348</td>
      <td>12</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>42</th>
      <td>41304</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>43</th>
      <td>45060</td>
      <td>13</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>44</th>
      <td>38523</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>45</th>
      <td>18500</td>
      <td>16</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>46</th>
      <td>12445</td>
      <td>14</td>
      <td>0.010</td>
    </tr>
    <tr>
      <th>47</th>
      <td>8681</td>
      <td>21</td>
      <td>0.006</td>
    </tr>
    <tr>
      <th>48</th>
      <td>5693</td>
      <td>10</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>49</th>
      <td>764</td>
      <td>4</td>
      <td>-0.147</td>
    </tr>
    <tr>
      <th>50</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>51</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>52</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>53</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>54</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>55</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>56</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>57</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>58</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>59</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>60</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>61</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>62</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>63</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>64</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>65</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>66</th>
      <td>24</td>
      <td>24</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>67</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>68</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>69</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>70</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>71</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>72</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>73</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>74</th>
      <td>22</td>
      <td>22</td>
      <td>-4.727</td>
    </tr>
    <tr>
      <th>75</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>76</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>77</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>78</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>79</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>80</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>81</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>82</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>83</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>84</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>85</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>86</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>87</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>88</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>89</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>90</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>91</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>92</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>93</th>
      <td>4444</td>
      <td>16</td>
      <td>0.014</td>
    </tr>
    <tr>
      <th>94</th>
      <td>10372</td>
      <td>12</td>
      <td>-0.008</td>
    </tr>
    <tr>
      <th>95</th>
      <td>6858</td>
      <td>14</td>
      <td>0.017</td>
    </tr>
    <tr>
      <th>96</th>
      <td>6350</td>
      <td>4</td>
      <td>-0.018</td>
    </tr>
    <tr>
      <th>97</th>
      <td>685</td>
      <td>10</td>
      <td>-0.035</td>
    </tr>
    <tr>
      <th>98</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>99</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>100</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>101</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>102</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>103</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>104</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>105</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>106</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>107</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>108</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>109</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>110</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>111</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>112</th>
      <td>2</td>
      <td>2</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>113</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>114</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>115</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>116</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>117</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>118</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>119</th>
      <td>5740</td>
      <td>10</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>120</th>
      <td>3144</td>
      <td>12</td>
      <td>-0.025</td>
    </tr>
    <tr>
      <th>121</th>
      <td>1074</td>
      <td>14</td>
      <td>0.112</td>
    </tr>
    <tr>
      <th>122</th>
      <td>414</td>
      <td>14</td>
      <td>0.290</td>
    </tr>
    <tr>
      <th>123</th>
      <td>52</td>
      <td>6</td>
      <td>1.692</td>
    </tr>
    <tr>
      <th>124</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>125</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>126</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>127</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>128</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>129</th>
      <td>21986</td>
      <td>6</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>130</th>
      <td>32890</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>131</th>
      <td>36375</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>132</th>
      <td>35936</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>133</th>
      <td>35147</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>134</th>
      <td>32391</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>135</th>
      <td>27556</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>136</th>
      <td>30340</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>137</th>
      <td>32559</td>
      <td>12</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>138</th>
      <td>31422</td>
      <td>4</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>139</th>
      <td>46054</td>
      <td>4</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>140</th>
      <td>37012</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>141</th>
      <td>16434</td>
      <td>8</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>142</th>
      <td>12189</td>
      <td>8</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>143</th>
      <td>7609</td>
      <td>16</td>
      <td>0.008</td>
    </tr>
    <tr>
      <th>144</th>
      <td>3523</td>
      <td>10</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>145</th>
      <td>1117</td>
      <td>14</td>
      <td>0.107</td>
    </tr>
    <tr>
      <th>146</th>
      <td>522</td>
      <td>10</td>
      <td>-0.046</td>
    </tr>
    <tr>
      <th>147</th>
      <td>84</td>
      <td>6</td>
      <td>1.048</td>
    </tr>
    <tr>
      <th>148</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>149</th>
      <td>22</td>
      <td>22</td>
      <td>-4.727</td>
    </tr>
    <tr>
      <th>150</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>151</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>152</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>153</th>
      <td>19475</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>154</th>
      <td>29241</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>155</th>
      <td>29927</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>156</th>
      <td>27603</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>157</th>
      <td>29764</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>158</th>
      <td>27839</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>159</th>
      <td>27561</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>160</th>
      <td>27765</td>
      <td>26</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>161</th>
      <td>33049</td>
      <td>14</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>162</th>
      <td>40622</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>163</th>
      <td>46352</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>164</th>
      <td>39102</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>165</th>
      <td>16542</td>
      <td>4</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>166</th>
      <td>12176</td>
      <td>6</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>167</th>
      <td>7946</td>
      <td>6</td>
      <td>0.011</td>
    </tr>
    <tr>
      <th>168</th>
      <td>3824</td>
      <td>2</td>
      <td>-0.015</td>
    </tr>
    <tr>
      <th>169</th>
      <td>1464</td>
      <td>10</td>
      <td>-0.016</td>
    </tr>
    <tr>
      <th>170</th>
      <td>529</td>
      <td>16</td>
      <td>0.121</td>
    </tr>
    <tr>
      <th>171</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>172</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>173</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>174</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>175</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>176</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>177</th>
      <td>17336</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>178</th>
      <td>28204</td>
      <td>14</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>179</th>
      <td>30534</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>180</th>
      <td>31481</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>181</th>
      <td>31749</td>
      <td>11</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>182</th>
      <td>31900</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>183</th>
      <td>31199</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>184</th>
      <td>32175</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>185</th>
      <td>37323</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>186</th>
      <td>43747</td>
      <td>17</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>187</th>
      <td>49083</td>
      <td>10</td>
      <td>-0.000</td>
    </tr>
    <tr>
      <th>188</th>
      <td>39079</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>189</th>
      <td>17674</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>190</th>
      <td>12669</td>
      <td>8</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>191</th>
      <td>9111</td>
      <td>12</td>
      <td>-0.009</td>
    </tr>
    <tr>
      <th>192</th>
      <td>4314</td>
      <td>10</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>193</th>
      <td>1511</td>
      <td>8</td>
      <td>0.021</td>
    </tr>
    <tr>
      <th>194</th>
      <td>671</td>
      <td>12</td>
      <td>-0.119</td>
    </tr>
    <tr>
      <th>195</th>
      <td>141</td>
      <td>10</td>
      <td>-0.170</td>
    </tr>
    <tr>
      <th>196</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>197</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>198</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>199</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>200</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>201</th>
      <td>17963</td>
      <td>8</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>202</th>
      <td>31949</td>
      <td>2</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>203</th>
      <td>36176</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>204</th>
      <td>36856</td>
      <td>6</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>205</th>
      <td>33549</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>206</th>
      <td>29777</td>
      <td>12</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>207</th>
      <td>28288</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>208</th>
      <td>29058</td>
      <td>21</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>209</th>
      <td>30372</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>210</th>
      <td>33004</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>211</th>
      <td>36889</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>212</th>
      <td>34047</td>
      <td>40</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>213</th>
      <td>14775</td>
      <td>8</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>214</th>
      <td>10746</td>
      <td>12</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>215</th>
      <td>7975</td>
      <td>10</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>216</th>
      <td>4130</td>
      <td>6</td>
      <td>0.021</td>
    </tr>
    <tr>
      <th>217</th>
      <td>3347</td>
      <td>16</td>
      <td>0.019</td>
    </tr>
    <tr>
      <th>218</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>219</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>220</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>221</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>222</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>223</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>224</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>225</th>
      <td>18366</td>
      <td>12</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>226</th>
      <td>27522</td>
      <td>12</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>227</th>
      <td>30871</td>
      <td>14</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>228</th>
      <td>30965</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>229</th>
      <td>28304</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>230</th>
      <td>26034</td>
      <td>17</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>231</th>
      <td>26968</td>
      <td>17</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>232</th>
      <td>27482</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>233</th>
      <td>14703</td>
      <td>12</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>234</th>
      <td>34053</td>
      <td>14</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>235</th>
      <td>47491</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>236</th>
      <td>37109</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>237</th>
      <td>16003</td>
      <td>12</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>238</th>
      <td>10920</td>
      <td>14</td>
      <td>0.011</td>
    </tr>
    <tr>
      <th>239</th>
      <td>8554</td>
      <td>10</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>240</th>
      <td>4189</td>
      <td>14</td>
      <td>0.029</td>
    </tr>
    <tr>
      <th>241</th>
      <td>1865</td>
      <td>18</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>242</th>
      <td>637</td>
      <td>8</td>
      <td>0.050</td>
    </tr>
    <tr>
      <th>243</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>244</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>245</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>246</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>247</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>248</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>249</th>
      <td>23209</td>
      <td>28</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>250</th>
      <td>31854</td>
      <td>22</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>251</th>
      <td>35269</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>252</th>
      <td>35590</td>
      <td>2</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>253</th>
      <td>33311</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>254</th>
      <td>29553</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>255</th>
      <td>28840</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>256</th>
      <td>28570</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>257</th>
      <td>26843</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>258</th>
      <td>27662</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>259</th>
      <td>43328</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>260</th>
      <td>33674</td>
      <td>12</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>261</th>
      <td>14420</td>
      <td>20</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>262</th>
      <td>11125</td>
      <td>22</td>
      <td>-0.009</td>
    </tr>
    <tr>
      <th>263</th>
      <td>8021</td>
      <td>6</td>
      <td>0.011</td>
    </tr>
    <tr>
      <th>264</th>
      <td>4042</td>
      <td>8</td>
      <td>0.008</td>
    </tr>
    <tr>
      <th>265</th>
      <td>1581</td>
      <td>12</td>
      <td>-0.051</td>
    </tr>
    <tr>
      <th>266</th>
      <td>767</td>
      <td>10</td>
      <td>-0.031</td>
    </tr>
    <tr>
      <th>267</th>
      <td>77</td>
      <td>8</td>
      <td>0.416</td>
    </tr>
    <tr>
      <th>268</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>269</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>270</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>271</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>272</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>273</th>
      <td>7871</td>
      <td>20</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>274</th>
      <td>19202</td>
      <td>20</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>275</th>
      <td>24797</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>276</th>
      <td>26383</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>277</th>
      <td>25925</td>
      <td>14</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>278</th>
      <td>25737</td>
      <td>4</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>279</th>
      <td>25925</td>
      <td>22</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>280</th>
      <td>25956</td>
      <td>4</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>281</th>
      <td>27778</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>282</th>
      <td>31118</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>283</th>
      <td>36644</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>284</th>
      <td>33449</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>285</th>
      <td>14266</td>
      <td>16</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>286</th>
      <td>11333</td>
      <td>8</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>287</th>
      <td>6889</td>
      <td>10</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>288</th>
      <td>4018</td>
      <td>10</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>289</th>
      <td>1437</td>
      <td>12</td>
      <td>-0.056</td>
    </tr>
    <tr>
      <th>290</th>
      <td>487</td>
      <td>8</td>
      <td>0.066</td>
    </tr>
    <tr>
      <th>291</th>
      <td>44</td>
      <td>10</td>
      <td>-0.545</td>
    </tr>
    <tr>
      <th>292</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>293</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>294</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>295</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>296</th>
      <td>22</td>
      <td>22</td>
      <td>-4.727</td>
    </tr>
    <tr>
      <th>297</th>
      <td>20609</td>
      <td>8</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>298</th>
      <td>29579</td>
      <td>4</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>299</th>
      <td>31940</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>300</th>
      <td>31176</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>301</th>
      <td>30881</td>
      <td>4</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>302</th>
      <td>29127</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>303</th>
      <td>24714</td>
      <td>14</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>304</th>
      <td>26697</td>
      <td>2</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>305</th>
      <td>34595</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>306</th>
      <td>43615</td>
      <td>12</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>307</th>
      <td>46968</td>
      <td>16</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>308</th>
      <td>36983</td>
      <td>6</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>309</th>
      <td>15147</td>
      <td>8</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>310</th>
      <td>11393</td>
      <td>10</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>311</th>
      <td>9863</td>
      <td>16</td>
      <td>0.006</td>
    </tr>
    <tr>
      <th>312</th>
      <td>3266</td>
      <td>10</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>313</th>
      <td>1305</td>
      <td>10</td>
      <td>-0.018</td>
    </tr>
    <tr>
      <th>314</th>
      <td>512</td>
      <td>6</td>
      <td>0.172</td>
    </tr>
    <tr>
      <th>315</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>316</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>317</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>318</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>319</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>320</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>321</th>
      <td>17768</td>
      <td>8</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>322</th>
      <td>27147</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>323</th>
      <td>29884</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>324</th>
      <td>29430</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>325</th>
      <td>27901</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>326</th>
      <td>26655</td>
      <td>14</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>327</th>
      <td>25183</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>328</th>
      <td>26877</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>329</th>
      <td>32161</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>330</th>
      <td>36682</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>331</th>
      <td>40186</td>
      <td>6</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>332</th>
      <td>36156</td>
      <td>6</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>333</th>
      <td>14553</td>
      <td>8</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>334</th>
      <td>12016</td>
      <td>4</td>
      <td>-0.009</td>
    </tr>
    <tr>
      <th>335</th>
      <td>10456</td>
      <td>4</td>
      <td>-0.011</td>
    </tr>
    <tr>
      <th>336</th>
      <td>2932</td>
      <td>18</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>337</th>
      <td>320</td>
      <td>10</td>
      <td>-0.075</td>
    </tr>
    <tr>
      <th>338</th>
      <td>529</td>
      <td>4</td>
      <td>-0.212</td>
    </tr>
    <tr>
      <th>339</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>340</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>341</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>342</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>343</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>344</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>345</th>
      <td>14670</td>
      <td>12</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>346</th>
      <td>26073</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>347</th>
      <td>30222</td>
      <td>0</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>348</th>
      <td>29467</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>349</th>
      <td>29552</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>350</th>
      <td>28245</td>
      <td>14</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>351</th>
      <td>26927</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>352</th>
      <td>27139</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>353</th>
      <td>30420</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>354</th>
      <td>40696</td>
      <td>12</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>355</th>
      <td>44787</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>356</th>
      <td>33528</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>357</th>
      <td>15096</td>
      <td>18</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>358</th>
      <td>12050</td>
      <td>10</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>359</th>
      <td>7991</td>
      <td>12</td>
      <td>-0.010</td>
    </tr>
    <tr>
      <th>360</th>
      <td>3508</td>
      <td>8</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>361</th>
      <td>1441</td>
      <td>14</td>
      <td>0.083</td>
    </tr>
    <tr>
      <th>362</th>
      <td>504</td>
      <td>20</td>
      <td>-0.095</td>
    </tr>
    <tr>
      <th>363</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>364</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>365</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>366</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>367</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>368</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>369</th>
      <td>14490</td>
      <td>6</td>
      <td>0.006</td>
    </tr>
    <tr>
      <th>370</th>
      <td>25429</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>371</th>
      <td>28388</td>
      <td>6</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>372</th>
      <td>29515</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>373</th>
      <td>28853</td>
      <td>12</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>374</th>
      <td>27727</td>
      <td>14</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>375</th>
      <td>26103</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>376</th>
      <td>20122</td>
      <td>4</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>377</th>
      <td>18183</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>378</th>
      <td>37127</td>
      <td>4</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>379</th>
      <td>41759</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>380</th>
      <td>37693</td>
      <td>14</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>381</th>
      <td>14961</td>
      <td>4</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>382</th>
      <td>11829</td>
      <td>8</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>383</th>
      <td>7818</td>
      <td>14</td>
      <td>0.015</td>
    </tr>
    <tr>
      <th>384</th>
      <td>3588</td>
      <td>6</td>
      <td>0.025</td>
    </tr>
    <tr>
      <th>385</th>
      <td>1419</td>
      <td>8</td>
      <td>0.023</td>
    </tr>
    <tr>
      <th>386</th>
      <td>633</td>
      <td>16</td>
      <td>0.101</td>
    </tr>
    <tr>
      <th>387</th>
      <td>28</td>
      <td>28</td>
      <td>-0.571</td>
    </tr>
    <tr>
      <th>388</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>389</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>390</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>391</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>392</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>393</th>
      <td>19269</td>
      <td>4</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>394</th>
      <td>28959</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>395</th>
      <td>22797</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>396</th>
      <td>34075</td>
      <td>8</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>397</th>
      <td>30348</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>398</th>
      <td>26656</td>
      <td>26</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>399</th>
      <td>30223</td>
      <td>12</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>400</th>
      <td>30910</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>401</th>
      <td>33468</td>
      <td>16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>402</th>
      <td>40218</td>
      <td>12</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>403</th>
      <td>45155</td>
      <td>16</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>404</th>
      <td>36726</td>
      <td>18</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>405</th>
      <td>16604</td>
      <td>10</td>
      <td>-0.001</td>
    </tr>
    <tr>
      <th>406</th>
      <td>12023</td>
      <td>24</td>
      <td>0.008</td>
    </tr>
    <tr>
      <th>407</th>
      <td>7937</td>
      <td>6</td>
      <td>0.011</td>
    </tr>
    <tr>
      <th>408</th>
      <td>8256</td>
      <td>10</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>409</th>
      <td>483</td>
      <td>20</td>
      <td>-0.099</td>
    </tr>
    <tr>
      <th>410</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>411</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>412</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>413</th>
      <td>289</td>
      <td>14</td>
      <td>0.415</td>
    </tr>
    <tr>
      <th>414</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>415</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>416</th>
      <td>2182</td>
      <td>8</td>
      <td>0.015</td>
    </tr>
    <tr>
      <th>417</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>418</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>419</th>
      <td>1257</td>
      <td>10</td>
      <td>-0.019</td>
    </tr>
    <tr>
      <th>420</th>
      <td>2620</td>
      <td>12</td>
      <td>-0.031</td>
    </tr>
    <tr>
      <th>421</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>422</th>
      <td>1259</td>
      <td>10</td>
      <td>-0.019</td>
    </tr>
    <tr>
      <th>423</th>
      <td>766</td>
      <td>6</td>
      <td>0.115</td>
    </tr>
    <tr>
      <th>424</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>425</th>
      <td>28</td>
      <td>28</td>
      <td>-0.571</td>
    </tr>
    <tr>
      <th>426</th>
      <td>5139</td>
      <td>2</td>
      <td>-0.011</td>
    </tr>
    <tr>
      <th>427</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>428</th>
      <td>2792</td>
      <td>6</td>
      <td>0.032</td>
    </tr>
    <tr>
      <th>429</th>
      <td>2357</td>
      <td>4</td>
      <td>-0.048</td>
    </tr>
    <tr>
      <th>430</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>431</th>
      <td>1685</td>
      <td>6</td>
      <td>0.052</td>
    </tr>
    <tr>
      <th>432</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>433</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>434</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>435</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>436</th>
      <td>248</td>
      <td>16</td>
      <td>0.258</td>
    </tr>
    <tr>
      <th>437</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>438</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>439</th>
      <td>883</td>
      <td>12</td>
      <td>-0.091</td>
    </tr>
    <tr>
      <th>440</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>441</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>442</th>
      <td>1222</td>
      <td>12</td>
      <td>-0.065</td>
    </tr>
    <tr>
      <th>443</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>444</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>445</th>
      <td>64</td>
      <td>6</td>
      <td>1.375</td>
    </tr>
    <tr>
      <th>446</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>447</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>448</th>
      <td>2548</td>
      <td>6</td>
      <td>0.035</td>
    </tr>
    <tr>
      <th>449</th>
      <td>1194</td>
      <td>6</td>
      <td>0.074</td>
    </tr>
    <tr>
      <th>450</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>451</th>
      <td>3751</td>
      <td>4</td>
      <td>-0.030</td>
    </tr>
    <tr>
      <th>452</th>
      <td>308</td>
      <td>10</td>
      <td>-0.078</td>
    </tr>
    <tr>
      <th>453</th>
      <td>59</td>
      <td>8</td>
      <td>0.542</td>
    </tr>
    <tr>
      <th>454</th>
      <td>39</td>
      <td>6</td>
      <td>2.256</td>
    </tr>
    <tr>
      <th>455</th>
      <td>824</td>
      <td>10</td>
      <td>-0.029</td>
    </tr>
    <tr>
      <th>456</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>457</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>458</th>
      <td>438</td>
      <td>6</td>
      <td>0.201</td>
    </tr>
    <tr>
      <th>459</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>460</th>
      <td>59</td>
      <td>16</td>
      <td>1.085</td>
    </tr>
    <tr>
      <th>461</th>
      <td>83</td>
      <td>16</td>
      <td>0.771</td>
    </tr>
    <tr>
      <th>462</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>463</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>464</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>465</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>466</th>
      <td>984</td>
      <td>6</td>
      <td>0.089</td>
    </tr>
    <tr>
      <th>467</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>468</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>469</th>
      <td>6016</td>
      <td>8</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>470</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>471</th>
      <td>2620</td>
      <td>2</td>
      <td>-0.021</td>
    </tr>
    <tr>
      <th>472</th>
      <td>84</td>
      <td>8</td>
      <td>0.381</td>
    </tr>
    <tr>
      <th>473</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>474</th>
      <td>2728</td>
      <td>8</td>
      <td>0.012</td>
    </tr>
    <tr>
      <th>475</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>476</th>
      <td>3755</td>
      <td>8</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>477</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>478</th>
      <td>1908</td>
      <td>6</td>
      <td>0.046</td>
    </tr>
    <tr>
      <th>479</th>
      <td>904</td>
      <td>4</td>
      <td>-0.124</td>
    </tr>
    <tr>
      <th>480</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>481</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>482</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>483</th>
      <td>317</td>
      <td>8</td>
      <td>0.101</td>
    </tr>
    <tr>
      <th>484</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>485</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>486</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>487</th>
      <td>912</td>
      <td>14</td>
      <td>0.132</td>
    </tr>
    <tr>
      <th>488</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>489</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>490</th>
      <td>3820</td>
      <td>10</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>491</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>492</th>
      <td>5119</td>
      <td>6</td>
      <td>0.017</td>
    </tr>
    <tr>
      <th>493</th>
      <td>1819</td>
      <td>8</td>
      <td>0.018</td>
    </tr>
    <tr>
      <th>494</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>495</th>
      <td>3256</td>
      <td>16</td>
      <td>0.020</td>
    </tr>
    <tr>
      <th>496</th>
      <td>873</td>
      <td>6</td>
      <td>0.101</td>
    </tr>
    <tr>
      <th>497</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>498</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>499</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>500</th>
      <td>6108</td>
      <td>4</td>
      <td>-0.018</td>
    </tr>
    <tr>
      <th>501</th>
      <td>28</td>
      <td>28</td>
      <td>-0.571</td>
    </tr>
    <tr>
      <th>502</th>
      <td>313</td>
      <td>12</td>
      <td>-0.256</td>
    </tr>
    <tr>
      <th>503</th>
      <td>1878</td>
      <td>10</td>
      <td>-0.013</td>
    </tr>
    <tr>
      <th>504</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>505</th>
      <td>936</td>
      <td>8</td>
      <td>0.034</td>
    </tr>
    <tr>
      <th>506</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>507</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>508</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>509</th>
      <td>288</td>
      <td>14</td>
      <td>0.417</td>
    </tr>
    <tr>
      <th>510</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>511</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>512</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>513</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>514</th>
      <td>8733</td>
      <td>14</td>
      <td>0.014</td>
    </tr>
    <tr>
      <th>515</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>516</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>517</th>
      <td>1391</td>
      <td>6</td>
      <td>0.063</td>
    </tr>
    <tr>
      <th>518</th>
      <td>3488</td>
      <td>8</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>519</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>520</th>
      <td>3037</td>
      <td>12</td>
      <td>-0.026</td>
    </tr>
    <tr>
      <th>521</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>522</th>
      <td>18631</td>
      <td>14</td>
      <td>0.006</td>
    </tr>
    <tr>
      <th>523</th>
      <td>30</td>
      <td>30</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>524</th>
      <td>2664</td>
      <td>4</td>
      <td>-0.042</td>
    </tr>
    <tr>
      <th>525</th>
      <td>8023</td>
      <td>2</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>526</th>
      <td>2470</td>
      <td>12</td>
      <td>-0.032</td>
    </tr>
    <tr>
      <th>527</th>
      <td>2697</td>
      <td>6</td>
      <td>0.033</td>
    </tr>
    <tr>
      <th>528</th>
      <td>937</td>
      <td>14</td>
      <td>0.128</td>
    </tr>
    <tr>
      <th>529</th>
      <td>33</td>
      <td>6</td>
      <td>2.667</td>
    </tr>
    <tr>
      <th>530</th>
      <td>409</td>
      <td>8</td>
      <td>0.078</td>
    </tr>
    <tr>
      <th>531</th>
      <td>250</td>
      <td>14</td>
      <td>0.480</td>
    </tr>
    <tr>
      <th>532</th>
      <td>95</td>
      <td>6</td>
      <td>0.926</td>
    </tr>
    <tr>
      <th>533</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>534</th>
      <td>531</td>
      <td>12</td>
      <td>-0.151</td>
    </tr>
    <tr>
      <th>535</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>536</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>537</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>538</th>
      <td>3120</td>
      <td>10</td>
      <td>-0.008</td>
    </tr>
    <tr>
      <th>539</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>540</th>
      <td>5476</td>
      <td>6</td>
      <td>0.016</td>
    </tr>
    <tr>
      <th>541</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>542</th>
      <td>4475</td>
      <td>10</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>543</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>544</th>
      <td>9358</td>
      <td>6</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>545</th>
      <td>3562</td>
      <td>0</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>546</th>
      <td>7771</td>
      <td>10</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>547</th>
      <td>2261</td>
      <td>8</td>
      <td>0.014</td>
    </tr>
    <tr>
      <th>548</th>
      <td>5689</td>
      <td>2</td>
      <td>-0.010</td>
    </tr>
    <tr>
      <th>549</th>
      <td>642</td>
      <td>12</td>
      <td>-0.125</td>
    </tr>
    <tr>
      <th>550</th>
      <td>4804</td>
      <td>8</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>551</th>
      <td>949</td>
      <td>18</td>
      <td>0.008</td>
    </tr>
    <tr>
      <th>552</th>
      <td>1517</td>
      <td>10</td>
      <td>-0.016</td>
    </tr>
    <tr>
      <th>553</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>554</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>555</th>
      <td>144</td>
      <td>6</td>
      <td>0.611</td>
    </tr>
    <tr>
      <th>556</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>557</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>558</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>559</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>560</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>561</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>562</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>563</th>
      <td>3284</td>
      <td>18</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>564</th>
      <td>3546</td>
      <td>16</td>
      <td>0.018</td>
    </tr>
    <tr>
      <th>565</th>
      <td>5425</td>
      <td>12</td>
      <td>-0.015</td>
    </tr>
    <tr>
      <th>566</th>
      <td>1421</td>
      <td>6</td>
      <td>0.062</td>
    </tr>
    <tr>
      <th>567</th>
      <td>4356</td>
      <td>10</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>568</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>569</th>
      <td>1182</td>
      <td>14</td>
      <td>0.102</td>
    </tr>
    <tr>
      <th>570</th>
      <td>1965</td>
      <td>10</td>
      <td>-0.012</td>
    </tr>
    <tr>
      <th>571</th>
      <td>4256</td>
      <td>10</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>572</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>573</th>
      <td>3487</td>
      <td>8</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>574</th>
      <td>2614</td>
      <td>4</td>
      <td>-0.043</td>
    </tr>
    <tr>
      <th>575</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>576</th>
      <td>877</td>
      <td>14</td>
      <td>0.137</td>
    </tr>
    <tr>
      <th>577</th>
      <td>364</td>
      <td>12</td>
      <td>-0.220</td>
    </tr>
    <tr>
      <th>578</th>
      <td>269</td>
      <td>20</td>
      <td>-0.178</td>
    </tr>
    <tr>
      <th>579</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>580</th>
      <td>58</td>
      <td>10</td>
      <td>-0.414</td>
    </tr>
    <tr>
      <th>581</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>582</th>
      <td>775</td>
      <td>16</td>
      <td>0.083</td>
    </tr>
    <tr>
      <th>583</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>584</th>
      <td>281</td>
      <td>8</td>
      <td>0.114</td>
    </tr>
    <tr>
      <th>585</th>
      <td>2047</td>
      <td>6</td>
      <td>0.043</td>
    </tr>
    <tr>
      <th>586</th>
      <td>1581</td>
      <td>12</td>
      <td>-0.051</td>
    </tr>
    <tr>
      <th>587</th>
      <td>2740</td>
      <td>6</td>
      <td>0.032</td>
    </tr>
    <tr>
      <th>588</th>
      <td>4894</td>
      <td>12</td>
      <td>-0.016</td>
    </tr>
    <tr>
      <th>589</th>
      <td>6245</td>
      <td>2</td>
      <td>-0.009</td>
    </tr>
    <tr>
      <th>590</th>
      <td>6584</td>
      <td>8</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>591</th>
      <td>57</td>
      <td>12</td>
      <td>-1.404</td>
    </tr>
    <tr>
      <th>592</th>
      <td>5373</td>
      <td>10</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>593</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>594</th>
      <td>6536</td>
      <td>10</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>595</th>
      <td>5434</td>
      <td>12</td>
      <td>-0.015</td>
    </tr>
    <tr>
      <th>596</th>
      <td>9319</td>
      <td>8</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>597</th>
      <td>2486</td>
      <td>6</td>
      <td>0.035</td>
    </tr>
    <tr>
      <th>598</th>
      <td>934</td>
      <td>4</td>
      <td>-0.120</td>
    </tr>
    <tr>
      <th>599</th>
      <td>1816</td>
      <td>6</td>
      <td>0.048</td>
    </tr>
    <tr>
      <th>600</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>601</th>
      <td>865</td>
      <td>10</td>
      <td>-0.028</td>
    </tr>
    <tr>
      <th>602</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>603</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>604</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>605</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>606</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>607</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>608</th>
      <td>1082</td>
      <td>16</td>
      <td>0.059</td>
    </tr>
    <tr>
      <th>609</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>610</th>
      <td>1199</td>
      <td>12</td>
      <td>-0.067</td>
    </tr>
    <tr>
      <th>611</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>612</th>
      <td>2677</td>
      <td>12</td>
      <td>-0.030</td>
    </tr>
    <tr>
      <th>613</th>
      <td>45</td>
      <td>20</td>
      <td>-1.067</td>
    </tr>
    <tr>
      <th>614</th>
      <td>1278</td>
      <td>16</td>
      <td>0.050</td>
    </tr>
    <tr>
      <th>615</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>616</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>617</th>
      <td>2680</td>
      <td>16</td>
      <td>0.024</td>
    </tr>
    <tr>
      <th>618</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>619</th>
      <td>2800</td>
      <td>14</td>
      <td>0.043</td>
    </tr>
    <tr>
      <th>620</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>621</th>
      <td>1121</td>
      <td>18</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>622</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>623</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>624</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>625</th>
      <td>24</td>
      <td>24</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>626</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>627</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>628</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>629</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>630</th>
      <td>150</td>
      <td>4</td>
      <td>-0.747</td>
    </tr>
    <tr>
      <th>631</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>632</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>633</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>634</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>635</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>636</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>637</th>
      <td>3390</td>
      <td>12</td>
      <td>-0.024</td>
    </tr>
    <tr>
      <th>638</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>639</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>640</th>
      <td>1398</td>
      <td>14</td>
      <td>0.086</td>
    </tr>
    <tr>
      <th>641</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>642</th>
      <td>1141</td>
      <td>8</td>
      <td>0.028</td>
    </tr>
    <tr>
      <th>643</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>644</th>
      <td>2267</td>
      <td>10</td>
      <td>-0.011</td>
    </tr>
    <tr>
      <th>645</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>646</th>
      <td>20</td>
      <td>20</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>647</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>648</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>649</th>
      <td>263</td>
      <td>10</td>
      <td>-0.091</td>
    </tr>
    <tr>
      <th>650</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>651</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>652</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>653</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>654</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>655</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>656</th>
      <td>1965</td>
      <td>16</td>
      <td>0.033</td>
    </tr>
    <tr>
      <th>657</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>658</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>659</th>
      <td>2500</td>
      <td>10</td>
      <td>-0.010</td>
    </tr>
    <tr>
      <th>660</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>661</th>
      <td>4877</td>
      <td>8</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>662</th>
      <td>2</td>
      <td>2</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>663</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>664</th>
      <td>1125</td>
      <td>20</td>
      <td>-0.043</td>
    </tr>
    <tr>
      <th>665</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>666</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>667</th>
      <td>1400</td>
      <td>6</td>
      <td>0.063</td>
    </tr>
    <tr>
      <th>668</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>669</th>
      <td>322</td>
      <td>8</td>
      <td>0.099</td>
    </tr>
    <tr>
      <th>670</th>
      <td>1906</td>
      <td>12</td>
      <td>-0.042</td>
    </tr>
    <tr>
      <th>671</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>672</th>
      <td>153</td>
      <td>8</td>
      <td>0.209</td>
    </tr>
    <tr>
      <th>673</th>
      <td>445</td>
      <td>12</td>
      <td>-0.180</td>
    </tr>
    <tr>
      <th>674</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>675</th>
      <td>30</td>
      <td>10</td>
      <td>-0.800</td>
    </tr>
    <tr>
      <th>676</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>677</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>678</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>679</th>
      <td>72</td>
      <td>6</td>
      <td>1.222</td>
    </tr>
    <tr>
      <th>680</th>
      <td>22</td>
      <td>22</td>
      <td>-4.727</td>
    </tr>
    <tr>
      <th>681</th>
      <td>4703</td>
      <td>4</td>
      <td>-0.024</td>
    </tr>
    <tr>
      <th>682</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>683</th>
      <td>2192</td>
      <td>8</td>
      <td>0.015</td>
    </tr>
    <tr>
      <th>684</th>
      <td>4562</td>
      <td>8</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>685</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>686</th>
      <td>4689</td>
      <td>16</td>
      <td>0.014</td>
    </tr>
    <tr>
      <th>687</th>
      <td>8040</td>
      <td>8</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>688</th>
      <td>7885</td>
      <td>8</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>689</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>690</th>
      <td>4972</td>
      <td>12</td>
      <td>-0.016</td>
    </tr>
    <tr>
      <th>691</th>
      <td>4809</td>
      <td>12</td>
      <td>-0.017</td>
    </tr>
    <tr>
      <th>692</th>
      <td>6898</td>
      <td>20</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>693</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>694</th>
      <td>2664</td>
      <td>24</td>
      <td>0.036</td>
    </tr>
    <tr>
      <th>695</th>
      <td>2827</td>
      <td>10</td>
      <td>-0.008</td>
    </tr>
    <tr>
      <th>696</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>697</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>698</th>
      <td>65</td>
      <td>16</td>
      <td>0.985</td>
    </tr>
    <tr>
      <th>699</th>
      <td>55</td>
      <td>16</td>
      <td>1.164</td>
    </tr>
    <tr>
      <th>700</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>701</th>
      <td>18</td>
      <td>18</td>
      <td>0.444</td>
    </tr>
    <tr>
      <th>702</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>703</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>704</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>705</th>
      <td>2362</td>
      <td>10</td>
      <td>-0.010</td>
    </tr>
    <tr>
      <th>706</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>707</th>
      <td>309</td>
      <td>10</td>
      <td>-0.078</td>
    </tr>
    <tr>
      <th>708</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>709</th>
      <td>2313</td>
      <td>8</td>
      <td>0.014</td>
    </tr>
    <tr>
      <th>710</th>
      <td>1788</td>
      <td>14</td>
      <td>0.067</td>
    </tr>
    <tr>
      <th>711</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>712</th>
      <td>23</td>
      <td>12</td>
      <td>-3.478</td>
    </tr>
    <tr>
      <th>713</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>714</th>
      <td>681</td>
      <td>14</td>
      <td>0.176</td>
    </tr>
    <tr>
      <th>715</th>
      <td>1879</td>
      <td>10</td>
      <td>-0.013</td>
    </tr>
    <tr>
      <th>716</th>
      <td>140</td>
      <td>8</td>
      <td>0.229</td>
    </tr>
    <tr>
      <th>717</th>
      <td>632</td>
      <td>12</td>
      <td>-0.127</td>
    </tr>
    <tr>
      <th>718</th>
      <td>918</td>
      <td>16</td>
      <td>0.070</td>
    </tr>
    <tr>
      <th>719</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>720</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>721</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>722</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>723</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>724</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>725</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>726</th>
      <td>22</td>
      <td>22</td>
      <td>-4.727</td>
    </tr>
    <tr>
      <th>727</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>728</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>729</th>
      <td>4</td>
      <td>4</td>
      <td>-28.000</td>
    </tr>
    <tr>
      <th>730</th>
      <td>28</td>
      <td>28</td>
      <td>-0.571</td>
    </tr>
    <tr>
      <th>731</th>
      <td>16</td>
      <td>16</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>732</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>733</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>734</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>735</th>
      <td>12</td>
      <td>12</td>
      <td>-6.667</td>
    </tr>
    <tr>
      <th>736</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>737</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>738</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>739</th>
      <td>10</td>
      <td>10</td>
      <td>-2.400</td>
    </tr>
    <tr>
      <th>740</th>
      <td>6</td>
      <td>6</td>
      <td>14.667</td>
    </tr>
    <tr>
      <th>741</th>
      <td>22</td>
      <td>22</td>
      <td>-4.727</td>
    </tr>
    <tr>
      <th>742</th>
      <td>14</td>
      <td>14</td>
      <td>8.571</td>
    </tr>
    <tr>
      <th>743</th>
      <td>8</td>
      <td>8</td>
      <td>4.000</td>
    </tr>
  </tbody>
</table>



```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
for ax, column, label in zip(axes, hourly.columns, ["Все операции", "Случаи мошенничества", "Fraud Rate, %"]):
    ax.plot(hourly.index, hourly[column], linewidth=1)
    ax.set_ylabel(label)
axes[-1].set_xlabel("Шаг симуляции")
fig.tight_layout()
plt.show()
```


    
![png](analysis-files/analysis_47_0.png)
    


Верхняя панель показывает нагрузку. Максимум — 51 352 операции на шаге 19, из них 11 мошеннических. На средней панели пик приходится на шаг 212: 40 случаев из 34 047 операций (0,117%). Нижняя панель показывает долю. В 320 часах она достигает 100%, причём в каждом из этих часов было не более 30 операций. Например, на шаге 523 зафиксировано 30 случаев из 30. Высокая доля здесь сочетается с малым объёмом. Такая структура может отражать особенности симуляции.

##### CASH_OUT и TRANSFER во времени

Сравним абсолютные почасовые объёмы на одной шкале. Дополнительно проверим распределение меток по всем типам на полном наборе.


```python
by_type = temporal.groupby("type", observed=True)["isFraud"].agg(transactions="size", fraud_count="sum")
display(by_type)
selected = temporal.loc[temporal["type"].isin(["CASH_OUT", "TRANSFER"])]
type_hours = (selected.groupby(["step", "type"], observed=True).size()
              .unstack(fill_value=0).reindex(hourly.index, fill_value=0))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>transactions</th>
      <th>fraud_count</th>
    </tr>
    <tr>
      <th>type</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>CASH_IN</th>
      <td>1399284</td>
      <td>0</td>
    </tr>
    <tr>
      <th>CASH_OUT</th>
      <td>2237500</td>
      <td>4116</td>
    </tr>
    <tr>
      <th>DEBIT</th>
      <td>41432</td>
      <td>0</td>
    </tr>
    <tr>
      <th>PAYMENT</th>
      <td>2151495</td>
      <td>0</td>
    </tr>
    <tr>
      <th>TRANSFER</th>
      <td>532909</td>
      <td>4097</td>
    </tr>
  </tbody>
</table>



```python
ax = type_hours.plot(figsize=(13, 4), linewidth=1)
ax.set_xlabel("Шаг симуляции")
ax.set_ylabel("Операции за час")
plt.tight_layout()
plt.show()
```


    
![png](analysis-files/analysis_51_0.png)
    


Оба типа часто достигают высоких объёмов в одни и те же периоды. За весь период CASH_OUT встречается чаще: 2 237 500 операций против 532 909 TRANSFER. При этом число мошеннических операций близко: 4 116 и 4 097 соответственно. Доля внутри TRANSFER выше (около 0,77% против 0,18% у CASH_OUT).

#### 9.5. Суточный цикл

Сведём шаги 1, 25, 49 и далее в час 0, а шаги 24, 48, 72 и далее — в час 23. Это положение внутри суток симуляции. В CSV наблюдаются шаги 1–743. Последние сутки заканчиваются на часе 22, поэтому рядом с объёмом укажем число наблюдавшихся дней. Fraud Rate считаем по суммарным числам операций.


```python
cycle_hour = ((hourly.index - 1) % 24).rename("hour")
daily_cycle = hourly.groupby(cycle_hour).agg(
    observed_days=("transactions", "size"),
    transactions=("transactions", "sum"),
    fraud_count=("fraud_count", "sum"),
)
daily_cycle["fraud_rate_pct"] = 100 * daily_cycle["fraud_count"] / daily_cycle["transactions"]
display(daily_cycle.round(3))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>observed_days</th>
      <th>transactions</th>
      <th>fraud_count</th>
      <th>fraud_rate_pct</th>
    </tr>
    <tr>
      <th>hour</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>31</td>
      <td>27111</td>
      <td>358</td>
      <td>1.320</td>
    </tr>
    <tr>
      <th>1</th>
      <td>31</td>
      <td>9018</td>
      <td>372</td>
      <td>4.125</td>
    </tr>
    <tr>
      <th>2</th>
      <td>31</td>
      <td>2007</td>
      <td>326</td>
      <td>16.243</td>
    </tr>
    <tr>
      <th>3</th>
      <td>31</td>
      <td>1241</td>
      <td>274</td>
      <td>22.079</td>
    </tr>
    <tr>
      <th>4</th>
      <td>31</td>
      <td>1641</td>
      <td>366</td>
      <td>22.303</td>
    </tr>
    <tr>
      <th>5</th>
      <td>31</td>
      <td>3420</td>
      <td>358</td>
      <td>10.468</td>
    </tr>
    <tr>
      <th>6</th>
      <td>31</td>
      <td>8988</td>
      <td>328</td>
      <td>3.649</td>
    </tr>
    <tr>
      <th>7</th>
      <td>31</td>
      <td>26915</td>
      <td>368</td>
      <td>1.367</td>
    </tr>
    <tr>
      <th>8</th>
      <td>31</td>
      <td>283518</td>
      <td>341</td>
      <td>0.120</td>
    </tr>
    <tr>
      <th>9</th>
      <td>31</td>
      <td>425729</td>
      <td>375</td>
      <td>0.088</td>
    </tr>
    <tr>
      <th>10</th>
      <td>31</td>
      <td>445992</td>
      <td>324</td>
      <td>0.073</td>
    </tr>
    <tr>
      <th>11</th>
      <td>31</td>
      <td>483418</td>
      <td>339</td>
      <td>0.070</td>
    </tr>
    <tr>
      <th>12</th>
      <td>31</td>
      <td>468474</td>
      <td>346</td>
      <td>0.074</td>
    </tr>
    <tr>
      <th>13</th>
      <td>31</td>
      <td>439653</td>
      <td>353</td>
      <td>0.080</td>
    </tr>
    <tr>
      <th>14</th>
      <td>31</td>
      <td>416686</td>
      <td>341</td>
      <td>0.082</td>
    </tr>
    <tr>
      <th>15</th>
      <td>31</td>
      <td>441612</td>
      <td>345</td>
      <td>0.078</td>
    </tr>
    <tr>
      <th>16</th>
      <td>31</td>
      <td>439941</td>
      <td>353</td>
      <td>0.080</td>
    </tr>
    <tr>
      <th>17</th>
      <td>31</td>
      <td>580509</td>
      <td>343</td>
      <td>0.059</td>
    </tr>
    <tr>
      <th>18</th>
      <td>31</td>
      <td>647814</td>
      <td>342</td>
      <td>0.053</td>
    </tr>
    <tr>
      <th>19</th>
      <td>31</td>
      <td>553728</td>
      <td>340</td>
      <td>0.061</td>
    </tr>
    <tr>
      <th>20</th>
      <td>31</td>
      <td>247806</td>
      <td>347</td>
      <td>0.140</td>
    </tr>
    <tr>
      <th>21</th>
      <td>31</td>
      <td>194555</td>
      <td>351</td>
      <td>0.180</td>
    </tr>
    <tr>
      <th>22</th>
      <td>31</td>
      <td>141257</td>
      <td>323</td>
      <td>0.229</td>
    </tr>
    <tr>
      <th>23</th>
      <td>30</td>
      <td>71587</td>
      <td>300</td>
      <td>0.419</td>
    </tr>
  </tbody>
</table>


Наибольшая совокупная доля мошенничества приходится на час 4: 366 из 1641 операций (22.30%). Максимум по числу случаев — 375 в час 9. Таблица объединяет дни симуляции. Устойчивость этого профиля во времени предстоит проверить на более поздних днях.

### 10. Key Findings

| Где проверено | Наблюдение | Решение для модели |
|---|---|---|
| Весь PaySim | 8 213 из 6 362 620 операций помечены как мошеннические (0,129%). | Оценивать precision, recall и PR-AUC. Показывать число обнаруженных случаев и ложных тревог. |
| Весь PaySim | Все размеченные случаи относятся к TRANSFER и CASH_OUT. | Включить тип операции в базовую модель и проверять качество по типам. |
| Весь PaySim | Часовые объёмы сильно различаются. В 320 малонагруженных часах все операции имеют метку мошенничества. | Проверять модель на более поздних шагах, сохраняя каждый шаг целиком. Сравнить качество с временными признаками и без них. Итоговый Fraud Rate текущего часа использует метки и недоступен при принятии решения. |
| Первые 100 000 строк | Распределения сумм двух классов перекрываются. | Проверить сумму в сочетании с типом операции и начальным балансом. |
| Первые 100 000 строк | Нулевой остаток отправителя встречается и у обычных переводов. Невязка получателя есть у 57 из 57 мошеннических и у 7 002 из 8 540 обычных TRANSFER. Precision правила — 0,81%. | Использовать конечные балансы для разбора завершённых операций. Для предварительного решения брать признаки, известные в момент запроса. |

**Следующий этап — Feature Engineering.** Начать с типа, суммы и начального баланса. Исторические признаки, в том числе Z-score суммы, рассчитывать по информации, доступной до текущей операции.

### 11. Feature Engineering

#### 11.1. Циклическое кодирование времени

Сохраняем исходный шаг и добавляем номер суток с нуля и положение внутри 24-часового цикла. Синус и косинус вместе задают точку на окружности. Благодаря этому часы 23 и 0 соседствуют и в представлении для модели. Для расчёта признаков достаточно шага самой операции.


```python
import numpy as np

temporal["hour"] = ((temporal["step"] - 1) % 24).astype("int8")
temporal["day_index"] = (temporal["step"] - 1) // 24
angle = 2 * np.pi * temporal["hour"].astype("float64") / 24
temporal["hour_sin"] = np.sin(angle)
temporal["hour_cos"] = np.cos(angle)

# Показываем переход от конца первых суток к началу вторых.
time_columns = ["step", "day_index", "hour", "hour_sin", "hour_cos"]
example = temporal.loc[temporal["step"].isin([1, 24, 25]), time_columns]
display(example.drop_duplicates("step").sort_values("step").round(4))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>step</th>
      <th>day_index</th>
      <th>hour</th>
      <th>hour_sin</th>
      <th>hour_cos</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>571039</th>
      <td>24</td>
      <td>0</td>
      <td>23</td>
      <td>-0.2588</td>
      <td>0.9659</td>
    </tr>
    <tr>
      <th>574255</th>
      <td>25</td>
      <td>1</td>
      <td>0</td>
      <td>0.0000</td>
      <td>1.0000</td>
    </tr>
  </tbody>
</table>


#### 11.2. Базовые признаки транзакции

Собираем одну строку на операцию из полного PaySim. Сумма и оба баланса берутся на момент до исполнения. Метка нужна для исследовательской проверки и будущего обучения. Исходный шаг сохраняем для временного разбиения.


```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent
csv_path = root / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
columns = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "isFraud"]
features = pd.read_csv(csv_path, usecols=columns, dtype={"type": "category", "isFraud": "int8"})
assert features[columns].notna().all().all()
```

##### Сумма и время

Переносим уже исследованные преобразования на все операции. Логарифм сжимает диапазон сумм. Час и номер суток отсчитываем от первого шага симуляции.


```python
features["log_amount"] = np.log1p(features["amount"])
features["hour"] = ((features["step"] - 1) % 24).astype("int8")
features["day_index"] = (features["step"] - 1) // 24
angle = 2 * np.pi * features["hour"].astype("float64") / 24
features["hour_sin"] = np.sin(angle)
features["hour_cos"] = np.cos(angle)
```

##### Сумма относительно начальных балансов

При сумме 100 и балансе отправителя 200 отношение равно 0,5. Для получателя оно показывает размер операции относительно его начального остатка. Смысл обоих отношений зависит от типа операции.

При нулевом остатке сохраняем пропуск в отношении и отдельный флаг нуля. Прибавление единицы изменило бы результат даже при положительном балансе, а при нуле вернуло бы саму сумму. Перед обучением логистической регрессии пропуск можно заполнить нулём в пайплайне, сохранив флаг.


```python
for role, balance_column in [("sender", "oldbalanceOrg"), ("recipient", "oldbalanceDest")]:
    balance = features[balance_column]
    zero = balance.eq(0)
    features[f"{role}_balance_zero"] = zero
    ratio = features["amount"].div(balance.mask(zero))
    features[f"amount_to_{role}_balance"] = ratio
    assert ratio.isna().equals(zero)
    assert not np.isinf(ratio).any()

features["amount_ge_sender_balance"] = features["amount"].ge(features["oldbalanceOrg"])
```

#### 11.3. Проверка внутри CASH_OUT и TRANSFER

Сравним классы внутри одного типа. Медианы отношений считаем только по определённым значениям. Доли нулевых балансов показывают, сколько операций выпало из соответствующей медианы. Условие «сумма ≥ баланс» включает и случаи нулевого начального остатка.


```python
focus = features.loc[features["type"].isin(["TRANSFER", "CASH_OUT"])]
comparison = focus.groupby(["type", "isFraud"], observed=True).agg(
    operations=("amount", "size"),
    sender_ratio_median=("amount_to_sender_balance", "median"),
    recipient_ratio_median=("amount_to_recipient_balance", "median"),
    sender_zero_share=("sender_balance_zero", "mean"),
    recipient_zero_share=("recipient_balance_zero", "mean"),
    amount_ge_balance_share=("amount_ge_sender_balance", "mean"),
)
display(comparison.round(4))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>operations</th>
      <th>sender_ratio_median</th>
      <th>recipient_ratio_median</th>
      <th>sender_zero_share</th>
      <th>recipient_zero_share</th>
      <th>amount_ge_balance_share</th>
    </tr>
    <tr>
      <th>type</th>
      <th>isFraud</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="2" valign="top">CASH_OUT</th>
      <th>0</th>
      <td>2233384</td>
      <td>4.7789</td>
      <td>0.1995</td>
      <td>0.4593</td>
      <td>0.1446</td>
      <td>0.8870</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4116</td>
      <td>1.0000</td>
      <td>0.9922</td>
      <td>0.0090</td>
      <td>0.3059</td>
      <td>0.9998</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">TRANSFER</th>
      <th>0</th>
      <td>528812</td>
      <td>16.2255</td>
      <td>0.3928</td>
      <td>0.5347</td>
      <td>0.1154</td>
      <td>0.9597</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4097</td>
      <td>1.0000</td>
      <td>1.5064</td>
      <td>0.0010</td>
      <td>0.9988</td>
      <td>0.9636</td>
    </tr>
  </tbody>
</table>


В TRANSFER медиана отношения суммы к положительному балансу отправителя составила 16.226 у обычных операций и 1.000 у мошеннических. Для получателя в этой же группе доля нулевых начальных балансов составила соответственно 11.5% и 99.9%. Это описательная проверка. Вклад признаков оценим позже на отложенных шагах.

### 12. Обучение и проверка модели

Используем таблицу `features` из раздела 11.2. Делим период по целым шагам в пропорции 60/20/20. На валидации сравниваем Average Precision (AP) и число найденных случаев при бюджете проверки 1% операций. Бюджет выбран для демонстрации. Выбираем модель по AP; при равенстве сохраняем базовую.


```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import joblib

steps = np.sort(features["step"].unique())
train_end = steps[int(len(steps) * 0.60) - 1]
valid_end = steps[int(len(steps) * 0.80) - 1]
step = features["step"].to_numpy()
parts = {"train": step <= train_end,
         "validation": (step > train_end) & (step <= valid_end),
         "test": step > valid_end}
y = features["isFraud"].to_numpy()
split_summary = pd.DataFrame([
    [name, step[m].min(), step[m].max(), m.sum(), y[m].sum(), y[m].mean()]
    for name, m in parts.items()
], columns=["period", "first_step", "last_step", "operations", "fraud", "fraud_share"])
display(split_summary)
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>period</th>
      <th>first_step</th>
      <th>last_step</th>
      <th>operations</th>
      <th>fraud</th>
      <th>fraud_share</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>train</td>
      <td>1</td>
      <td>445</td>
      <td>6010937</td>
      <td>5007</td>
      <td>0.000833</td>
    </tr>
    <tr>
      <th>1</th>
      <td>validation</td>
      <td>446</td>
      <td>594</td>
      <td>228103</td>
      <td>1552</td>
      <td>0.006804</td>
    </tr>
    <tr>
      <th>2</th>
      <td>test</td>
      <td>595</td>
      <td>743</td>
      <td>123580</td>
      <td>1654</td>
      <td>0.013384</td>
    </tr>
  </tbody>
</table>


#### 12.1. История отправителя

Для шага s считаем число исходящих операций этого отправителя в шагах от s−24 до s−1 включительно. Считываем ID в исходном порядке CSV. Для повторяющихся ID сортируем шаги и находим обе границы окна. Первая операция и операции без предшествующей истории получают ноль.


```python
sender = pd.read_csv(csv_path, usecols=["nameOrig"], dtype={"nameOrig": "category"})["nameOrig"]
assert len(sender) == len(features) and sender.notna().all()
ids = sender.cat.codes.to_numpy()
history = np.zeros(len(sender), dtype=np.int32)
repeat_rows = np.flatnonzero(sender.duplicated(keep=False))
# Раздельные диапазоны ключей исключают пересечение окон разных отправителей.
stride = int(step.max()) + 25
keys = ids[repeat_rows].astype("int64") * stride + step[repeat_rows]
sorted_keys = np.sort(keys)
history[repeat_rows] = (np.searchsorted(sorted_keys, keys)
                        - np.searchsorted(sorted_keys, keys - 24))
del sender, ids, repeat_rows, keys, sorted_keys
display(pd.DataFrame([
    [name, int((history[m] > 0).sum()), (history[m] > 0).mean()]
    for name, m in parts.items()
], columns=["period", "operations_with_history", "share"]))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>period</th>
      <th>operations_with_history</th>
      <th>share</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>train</td>
      <td>1096</td>
      <td>0.000182</td>
    </tr>
    <tr>
      <th>1</th>
      <td>validation</td>
      <td>7</td>
      <td>0.000031</td>
    </tr>
    <tr>
      <th>2</th>
      <td>test</td>
      <td>2</td>
      <td>0.000016</td>
    </tr>
  </tbody>
</table>


#### 12.2. Базовая логистическая регрессия и эксперимент

Тип кодируем индикаторами категорий обучающего периода. Для остатков и отношений используем log1p, чтобы уменьшить разброс. Пропуски отношений заполняем нулём вместе с флагом нулевого баланса. Масштабирование обучаем только на train. У обеих моделей одинаковые признаки и параметры, кроме счётчика истории.


```python
train = parts["train"]
categories = sorted(features.loc[train, "type"].unique())
inputs = {"log_amount": features["log_amount"]}
for col in ["oldbalanceOrg", "oldbalanceDest", "amount_to_sender_balance", "amount_to_recipient_balance"]:
    inputs["log1p_" + col] = np.log1p(features[col].fillna(0))
for col in ["sender_balance_zero", "recipient_balance_zero", "amount_ge_sender_balance", "hour_sin", "hour_cos"]:
    inputs[col] = features[col]
for kind in categories:
    inputs["type_" + kind] = features["type"].eq(kind)
inputs["sender_tx_count_24h"] = history
input_names = list(inputs)
X = np.column_stack([np.asarray(v, dtype="float32") for v in inputs.values()])
del inputs
scaler = StandardScaler().fit(X[train])
X = scaler.transform(X, copy=False)

def review_hits(labels, scores):
    count = max(1, int(len(labels) * 0.01))
    top = np.argsort(-scores, kind="stable")[:count]
    return count, int(labels[top].sum())

models = {}
results = []
thresholds = {}
for variant, width in [("baseline", X.shape[1] - 1), ("with_history", X.shape[1])]:
    model = LogisticRegression(solver="lbfgs", max_iter=350, tol=1e-7)
    with threadpool_limits(limits=4):
        model.fit(X[train, :width], y[train])
    models[variant] = model
    for period in ["train", "validation"]:
        mask = parts[period]
        scores = model.predict_proba(X[mask, :width])[:, 1]
        reviewed, hits = review_hits(y[mask], scores)
        results.append([variant, period, average_precision_score(y[mask], scores), reviewed, hits])
        if period == "validation":
            thresholds[variant] = np.partition(scores, -reviewed)[-reviewed]
metrics = pd.DataFrame(results, columns=["model", "period", "AP", "reviewed_top_1pct", "fraud_found"])
display(metrics)
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>period</th>
      <th>AP</th>
      <th>reviewed_top_1pct</th>
      <th>fraud_found</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>baseline</td>
      <td>train</td>
      <td>0.817471</td>
      <td>60109</td>
      <td>4874</td>
    </tr>
    <tr>
      <th>1</th>
      <td>baseline</td>
      <td>validation</td>
      <td>0.937902</td>
      <td>2281</td>
      <td>1474</td>
    </tr>
    <tr>
      <th>2</th>
      <td>with_history</td>
      <td>train</td>
      <td>0.817727</td>
      <td>60109</td>
      <td>4875</td>
    </tr>
    <tr>
      <th>3</th>
      <td>with_history</td>
      <td>validation</td>
      <td>0.938016</td>
      <td>2281</td>
      <td>1474</td>
    </tr>
  </tbody>
</table>


#### 12.3. Итог на последнем периоде

Выбираем модель по валидации и переносим порог валидации на тест. Реальная доля направленных на проверку может измениться вместе с распределением операций.


```python
valid_results = metrics[metrics["period"] == "validation"]
winner = valid_results.loc[valid_results["AP"].idxmax(), "model"]
final_model = models[winner]
width = final_model.n_features_in_
threshold = float(thresholds[winner])
test = parts["test"]
test_scores = final_model.predict_proba(X[test, :width])[:, 1]
flagged = test_scores >= threshold
actual = y[test]
tp = int(actual[flagged].sum())
fp = int(flagged.sum() - tp)
fn = int(actual.sum() - tp)
test_result = pd.DataFrame([dict(model=winner, AP=average_precision_score(actual, test_scores),
    threshold=threshold, found=tp, missed=fn, false_alerts=fp,
    precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn))])
display(test_result)
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>AP</th>
      <th>threshold</th>
      <th>found</th>
      <th>missed</th>
      <th>false_alerts</th>
      <th>precision</th>
      <th>recall</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>with_history</td>
      <td>0.946196</td>
      <td>0.016808</td>
      <td>1564</td>
      <td>90</td>
      <td>536</td>
      <td>0.744762</td>
      <td>0.945586</td>
    </tr>
  </tbody>
</table>


**Результат.** AP базовой модели на train и validation: 0.8175 и 0.9379. После добавления истории на валидации AP составил 0.9380. Для оценки разрыва учитываем изменение доли мошенничества между периодами. На последнем периоде выбранная модель with_history обнаружила 1564 операций, пропустила 90 и дала 536 ложных тревог. Результат относится к симуляции PaySim.


```python
model_path = root / "models" / "fraud_logistic.joblib"
model_path.parent.mkdir(exist_ok=True)
joblib.dump({"model": final_model, "scaler": scaler, "columns_before_scaling": input_names,
             "model_columns": input_names[:width], "threshold": threshold,
             "type_categories": categories}, model_path)
```

### 13. Эксперименты с историей операций

Сравниваем группы признаков по одной на прежних шагах train (1–445) и validation (446–594). Во всех вычислениях для шага s доступны только шаги строго меньше s. Граф ориентирован от nameOrig к nameDest и описывает взаимодействия в журнале PaySim. Финальный тест раздела 12 уже использовался.


```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

columns = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "nameOrig", "nameDest", "isFraud"]
# nrows допустим, поскольку CSV упорядочен по step (проверяем ниже).
n_dev = int(parts["train"].sum() + parts["validation"].sum())
dev = pd.read_csv(csv_path, usecols=columns, nrows=n_dev,
                  dtype={"nameOrig":"category", "nameDest":"category", "type":"category"})
hours = dev.step.to_numpy()
assert np.all(hours[1:] >= hours[:-1]) and hours[-1] == valid_end
orig = dev.pop("nameOrig").cat.codes.to_numpy()
dest = dev.pop("nameDest").cat.codes.to_numpy()
assert orig.min() >= 0 and dest.min() >= 0
amounts = dev.amount.to_numpy()
train_rows = hours <= train_end
val_rows = ~train_rows
labels = dev.isFraud.to_numpy()
signals = pd.DataFrame(index=dev.index)

```

#### Частота, уникальные контрагенты и степени графа

Для частоты считаем все исходящие операции за 1, 6 и 24 шага. Для уникальных связей каждая пара учитывается один раз. После контакта в час t пара активна в окне запросов t+1…t+24. Если контакт повторился, объединяем перекрывающиеся интервалы. Для степеней графа используем всю предшествующую историю: out_degree отправителя и in_degree получателя.


```python
stride = int(hours.max()) + 64
def event_counts(account, event_rows, event_hours):
    # Количество событий этого аккаунта, произошедших строго до текущего шага.
    keys = np.sort(account[event_rows].astype("int64") * stride + event_hours)
    base = account.astype("int64") * stride
    return np.searchsorted(keys, base + hours) - np.searchsorted(keys, base)

order = np.lexsort((hours, dest, orig))
first = np.r_[True, (orig[order][1:] != orig[order][:-1]) |
                     (dest[order][1:] != dest[order][:-1])]
gap = np.diff(hours[order])
starts = order[first | np.r_[True, gap > 24]]
ends = order[np.r_[first[1:], True] | np.r_[gap > 24, True]]
first_rows = order[first]
for account, recent, degree in [(orig, "unique_recipients_24h", "out_degree"),
                                (dest, "unique_senders_24h", "in_degree")]:
    signals[recent] = (event_counts(account, starts, hours[starts])
                       - event_counts(account, ends, hours[ends] + 24)).astype("int32")
    signals[degree] = event_counts(account, first_rows, hours[first_rows]).astype("int32")
    assert (signals[recent] >= 0).all() and (signals[recent] <= signals[degree]).all()

repeat = np.flatnonzero(pd.Series(orig).duplicated(keep=False))
q = orig[repeat].astype("int64") * stride + hours[repeat]
sorted_q = np.sort(q)
for window in (1, 6, 24):
    count = np.zeros(len(dev), dtype="int32")
    count[repeat] = np.searchsorted(sorted_q, q) - np.searchsorted(sorted_q, q-window)
    signals[f"sender_tx_count_{window}h"] = count
assert np.array_equal(signals["sender_tx_count_24h"], history[:n_dev])
del order, first, gap, starts, ends, first_rows
```

#### История суммы и энтропия

Z-score текущей суммы требует двух прошлых наблюдений и ненулевого стандартного отклонения (ddof=0). EWMA использует среднюю сумму каждого предыдущего активного часа отправителя, α=0,5. Энтропия в битах описывает распределение исходящих операций по получателям за 24 предыдущих часа. Один получатель даёт 0 бит. Показываем покрытие историей отдельно от доли положительных значений.


```python
for name in ["sender_amount_zscore", "sender_ewma_amount", "recipient_entropy_24h"]:
    signals[name] = np.zeros(len(dev), dtype="float32")
z_ok = np.zeros(len(dev), dtype=bool)
ewma_ok = np.zeros(len(dev), dtype=bool)
ordered = repeat[np.lexsort((hours[repeat], orig[repeat]))]
for rows in np.split(ordered, np.flatnonzero(np.diff(orig[ordered])) + 1):
    if not len(rows):
        continue
    previous = rows[:0]
    ewma = None
    for batch in np.split(rows, np.flatnonzero(np.diff(hours[rows])) + 1):
        if len(previous):
            ewma_ok[batch] = True
            signals.loc[batch, "sender_ewma_amount"] = np.float32(ewma)
            past = amounts[previous]
            if len(past) >= 2 and past.std() > 0:
                signals.loc[batch, "sender_amount_zscore"] = ((amounts[batch]-past.mean()) / past.std()).astype("float32")
                z_ok[batch] = True
            recent = previous[hours[previous] >= hours[batch[0]]-24]
            if len(recent):
                counts = np.unique(dest[recent], return_counts=True)[1]
                prob = counts / counts.sum()
                signals.loc[batch, "recipient_entropy_24h"] = np.float32(-np.sum(prob * np.log2(prob)))
        hour_mean = amounts[batch].mean()
        ewma = hour_mean if ewma is None else 0.5 * ewma + 0.5 * hour_mean
        previous = np.concatenate([previous, batch])
coverage = []
for column in signals:
    available = {"sender_amount_zscore": z_ok, "sender_ewma_amount": ewma_ok,
                 "recipient_entropy_24h": signals["sender_tx_count_24h"].to_numpy() > 0}.get(column)
    if available is None:
        available = signals[column].to_numpy() > 0
    positive = signals[column].to_numpy() != 0
    coverage.append([column, available[train_rows].sum(), available[val_rows].sum(),
                     positive[val_rows].sum(), available[val_rows & (labels == 1)].sum()])
display(pd.DataFrame(coverage, columns=["feature", "train_history", "valid_history",
                                        "valid_nonzero", "valid_fraud_with_history"]))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>feature</th>
      <th>train_history</th>
      <th>valid_history</th>
      <th>valid_nonzero</th>
      <th>valid_fraud_with_history</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>unique_recipients_24h</td>
      <td>1096</td>
      <td>7</td>
      <td>7</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>out_degree</td>
      <td>8304</td>
      <td>622</td>
      <td>622</td>
      <td>6</td>
    </tr>
    <tr>
      <th>2</th>
      <td>unique_senders_24h</td>
      <td>2345439</td>
      <td>5949</td>
      <td>5949</td>
      <td>22</td>
    </tr>
    <tr>
      <th>3</th>
      <td>in_degree</td>
      <td>3397907</td>
      <td>126858</td>
      <td>126858</td>
      <td>581</td>
    </tr>
    <tr>
      <th>4</th>
      <td>sender_tx_count_1h</td>
      <td>65</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>sender_tx_count_6h</td>
      <td>370</td>
      <td>2</td>
      <td>2</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>sender_tx_count_24h</td>
      <td>1096</td>
      <td>7</td>
      <td>7</td>
      <td>0</td>
    </tr>
    <tr>
      <th>7</th>
      <td>sender_amount_zscore</td>
      <td>13</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>8</th>
      <td>sender_ewma_amount</td>
      <td>8304</td>
      <td>622</td>
      <td>622</td>
      <td>6</td>
    </tr>
    <tr>
      <th>9</th>
      <td>recipient_entropy_24h</td>
      <td>1096</td>
      <td>7</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>


#### Сравнение при одном бюджете проверки

Используем те же базовые столбцы и масштабирование раздела 12. Для новых счётчиков, степеней и EWMA применяем log1p, для Z-score — знаковый log1p. При отсутствии истории числовой вклад равен нулю. Параметры масштабирования оцениваем на train. Неизменную на train группу оставляем с прогнозом базовой модели.


```python
groups = {"Z-score": ["sender_amount_zscore"], "EWMA": ["sender_ewma_amount"],
          "Frequency": [f"sender_tx_count_{w}h" for w in (1,6,24)],
          "Counterparties": ["unique_recipients_24h", "unique_senders_24h"],
          "Entropy": ["recipient_entropy_24h"], "Degree": ["out_degree", "in_degree"]}
base_X = X[:n_dev, :-1]
base_scores = models["baseline"].predict_proba(base_X[val_rows])[:, 1]
k = max(1, int(val_rows.sum() * 0.01))
records = []
def record(group, scores, train_ap):
    top = np.argsort(-scores, kind="stable")[:k]
    records.append([group, train_ap, average_precision_score(labels[val_rows], scores),
                    int(labels[val_rows][top].sum())])

base_train_ap = metrics.query("model == 'baseline' and period == 'train'")["AP"].iloc[0]
record("Baseline", base_scores, base_train_ap)
for group, names in groups.items():
    extra = signals[names].to_numpy(dtype="float32", copy=True)
    if not np.any(np.ptp(extra[train_rows], axis=0)):
        record(group, base_scores, base_train_ap)
        continue
    extra = np.sign(extra) * np.log1p(np.abs(extra))
    extra_scaler = StandardScaler().fit(extra[train_rows])
    design = np.column_stack([base_X, extra_scaler.transform(extra)])
    model = LogisticRegression(solver="lbfgs", max_iter=350, tol=1e-7)
    with threadpool_limits(limits=4):
        model.fit(design[train_rows], labels[train_rows])
        train_scores = model.predict_proba(design[train_rows])[:, 1]
        scores = model.predict_proba(design[val_rows])[:, 1]
    record(group, scores, average_precision_score(labels[train_rows], train_scores))
    del design, extra, train_scores
comparison = pd.DataFrame(records, columns=["group", "AP_train", "AP_validation", "found"])
comparison["delta_AP"] = comparison.AP_validation - comparison.AP_validation.iloc[0]
comparison["extra_found"] = comparison.found - comparison.found.iloc[0]
display(comparison)
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>group</th>
      <th>AP_train</th>
      <th>AP_validation</th>
      <th>found</th>
      <th>delta_AP</th>
      <th>extra_found</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Baseline</td>
      <td>0.817471</td>
      <td>0.937902</td>
      <td>1474</td>
      <td>0.000000</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Z-score</td>
      <td>0.817550</td>
      <td>0.937945</td>
      <td>1474</td>
      <td>0.000042</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>EWMA</td>
      <td>0.817427</td>
      <td>0.937894</td>
      <td>1474</td>
      <td>-0.000008</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Frequency</td>
      <td>0.817416</td>
      <td>0.937858</td>
      <td>1473</td>
      <td>-0.000044</td>
      <td>-1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Counterparties</td>
      <td>0.819234</td>
      <td>0.938823</td>
      <td>1475</td>
      <td>0.000921</td>
      <td>1</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Entropy</td>
      <td>0.817471</td>
      <td>0.937902</td>
      <td>1474</td>
      <td>0.000000</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Degree</td>
      <td>0.819357</td>
      <td>0.938498</td>
      <td>1469</td>
      <td>0.000595</td>
      <td>-5</td>
    </tr>
  </tbody>
</table>


**Вывод.** На валидации максимум AP у Counterparties (0.938823). При бюджете 2281 проверок максимум по обнаруженным случаям у Counterparties (1475 против 1474 у baseline). Покрытие и показатели приведены выше для каждой группы. Разрыв train/validation следует интерпретировать вместе с изменением доли целевого класса. Сравнение относится к одному периоду симуляции; ранее сохранённая модель и её тестовый результат относятся к разделу 12.
