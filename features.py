import pandas as pd

PAY_COLS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
BILL_COLS = [f'BILL_AMT{i}' for i in range(1, 7)]
PAGO_COLS = [f'PAY_AMT{i}' for i in range(1, 7)]
NUEVAS = ['UTIL_CUPO', 'RATIO_PAGO', 'MESES_ATRASO']


def crear_variables(df):
    """Agrega las 3 variables derivadas (operaciones por fila, sin ajuste con datos)."""
    out = df.copy()
    out['UTIL_CUPO'] = (out['BILL_AMT1'] / out['LIMIT_BAL']).clip(0, 2)
    out['RATIO_PAGO'] = (out[PAGO_COLS].sum(axis=1) / (out[BILL_COLS].clip(lower=0).sum(axis=1) + 1)).clip(0, 5)
    out['MESES_ATRASO'] = (out[PAY_COLS] > 0).sum(axis=1)
    return out
