# RiskFlow · Базовые признаки транзакции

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

## Сумма и время

Переносим уже исследованные преобразования на все операции. Логарифм сжимает диапазон сумм. Час и номер суток отсчитываем от первого шага симуляции.


```python
features["log_amount"] = np.log1p(features["amount"])
features["hour"] = ((features["step"] - 1) % 24).astype("int8")
features["day_index"] = (features["step"] - 1) // 24
angle = 2 * np.pi * features["hour"].astype("float64") / 24
features["hour_sin"] = np.sin(angle)
features["hour_cos"] = np.cos(angle)
```

## Сумма относительно начальных балансов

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

## Проверка внутри CASH_OUT и TRANSFER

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
