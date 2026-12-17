import numpy as np
import pandas as pd


def calc_ic(pred, label):
    df = pd.DataFrame({'pred': pred, 'label': label})
    df = df.dropna()
    if len(df) < 2:
        return 0.0, 0.0
    ic = df['pred'].corr(df['label'])
    ric = df['pred'].corr(df['label'], method='spearman')
    return ic, ric

def Cal_IC_IR(df, column1='LABEL0', column2='Pred'):
    ic = []
    ric = []

    for date in df.index.get_level_values(0).unique():
        daily_data = df.loc[date].copy()
        daily_data['LABEL0'] = daily_data[column1]
        daily_data['pred'] = daily_data[column2]
        ic_, ric_ = calc_ic(daily_data['pred'], daily_data['LABEL0'])
        ic.append(ic_)
        ric.append(ric_)

    metrics = {
        'IC': np.nanmean(ic),
        'ICIR': np.nanmean(ic) / np.nanstd(ic),
        'RankIC': np.nanmean(ric),
        'RankICIR': np.nanmean(ric) / np.nanstd(ric)
    }

    return metrics
