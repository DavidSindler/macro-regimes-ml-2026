# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 01: validate raw FRED snapshots and construct monthly features.
No imputation or full-sample scaling is performed. Dates are observation months,
not release dates; later forecasts must account for availability and revisions.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'processed'
MONTHS = pd.date_range('1969-01-01', '2025-12-01', freq='MS', name='date')
FEATURES = ['inflation_yoy', 'unemployment', 'industrial_production_yoy', 'fed_funds_rate', 'yield_spread']
SERIES = ['CPIAUCSL', 'UNRATE', 'INDPRO', 'FEDFUNDS', 'GS10', 'TB3MS', 'T10Y2Y', 'USREC']


def load_series(code):
    path = RAW / f'{code}.csv'
    df = pd.read_csv(path, na_values=['.'])
    if set(df.columns) != {'date', code}:
        raise ValueError(f'{path}: unexpected columns {list(df.columns)}')
    df['date'] = pd.to_datetime(df['date'], errors='raise')
    df[code] = pd.to_numeric(df[code], errors='raise')
    if df.date.isna().any() or df.date.duplicated().any():
        raise ValueError(f'{code}: missing or duplicate dates')
    s = df.set_index('date')[code].sort_index()
    if np.isinf(s).any() or s.notna().sum() == 0:
        raise ValueError(f'{code}: invalid numeric observations')
    if not s.index.to_series().between('1969-01-01', '2025-12-31').all():
        raise ValueError(f'{code}: dates outside requested range')
    if code != 'T10Y2Y' and not s.index.is_month_start.all():
        raise ValueError(f'{code}: expected month-start dates')
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = {code: load_series(code) for code in SERIES}
    audit = {'raw': {code: {'rows': len(s), 'missing': int(s.isna().sum()),
                          'missing_dates': s.index[s.isna()].strftime('%Y-%m-%d').tolist()}
                     for code, s in raw.items()}}
    manifest_path = RAW / 'download_manifest.json'
    if manifest_path.exists():
        manifest = {r['series']: r for r in json.loads(manifest_path.read_text())}
        for code, s in raw.items():
            if code not in manifest or len(s) != manifest[code]['rows'] or int(s.isna().sum()) != manifest[code]['missing']:
                raise ValueError(f'{code}: raw file does not match download manifest')
    monthly = pd.DataFrame(index=MONTHS)
    for code in SERIES:
        if code != 'T10Y2Y':
            monthly[code] = raw[code].reindex(MONTHS)
    monthly['T10Y2Y'] = raw['T10Y2Y'].resample('MS').mean().reindex(MONTHS)
    counts = raw['T10Y2Y'].resample('MS').count().reindex(MONTHS, fill_value=0)
    monthly['spread_daily_count'] = counts
    if not monthly['USREC'].isin([0, 1]).all():
        raise ValueError('USREC must contain a complete monthly binary indicator')
    for code in ['CPIAUCSL', 'INDPRO']:
        if (monthly[code].dropna() <= 0).any():
            raise ValueError(f'{code}: index levels must be positive')
    data = pd.DataFrame(index=MONTHS)
    data['inflation_yoy'] = 100 * (monthly.CPIAUCSL / monthly.CPIAUCSL.shift(12) - 1)
    data['unemployment'] = monthly.UNRATE
    data['industrial_production_yoy'] = 100 * (monthly.INDPRO / monthly.INDPRO.shift(12) - 1)
    data['fed_funds_rate'] = monthly.FEDFUNDS
    data['yield_spread'] = monthly.GS10 - monthly.TB3MS
    data['yield_spread_10y2y'] = monthly.T10Y2Y
    data['industrial_production_mom'] = 100 * np.log(monthly.INDPRO / monthly.INDPRO.shift(1))
    data['recession'] = monthly.USREC.astype(int)
    data['spread_daily_count'] = counts  # Alternative spread only
    # Construct onset labels on the uninterrupted calendar BEFORE filtering rows.
    # USREC transition is the operational onset convention used here.
    onset = ((data.recession == 1) & (data.recession.shift(1) == 0)).astype(float)
    onset.iloc[0] = np.nan
    data['recession_onset'] = onset
    for h in (6, 12):
        future = pd.concat([onset.shift(-j) for j in range(1, h+1)], axis=1)
        target = future.max(axis=1).where(future.notna().all(axis=1) & data.recession.eq(0))
        data[f'recession_next_{h}m'] = target.astype('Int64')
    # Optional future volatility targets; no imputation. Population SD annualized.
    for h in (6, 12):
        future_growth = pd.concat([data.industrial_production_mom.shift(-j) for j in range(1, h+1)], axis=1)
        data[f'ip_volatility_next_{h}m'] = future_growth.std(axis=1, ddof=0).where(future_growth.notna().all(axis=1)) * np.sqrt(12)
    data = data.loc['1970-01-01':].copy()
    data['features_complete'] = data[FEATURES].notna().all(axis=1)
    audit['analysis'] = {'months': len(data), 'complete_feature_months': int(data.features_complete.sum()),
                         'missing_feature_dates': {c: data.index[data[c].isna()].strftime('%Y-%m-%d').tolist() for c in FEATURES},
                         'alternative_spread_months_under_10_observations': data.index[data.yield_spread_10y2y.notna() & (data.spread_daily_count < 10)].strftime('%Y-%m-%d').tolist(),
                         'main_spread': 'GS10 minus TB3MS',
                          'alternative_spread_complete_months': int(data.yield_spread_10y2y.notna().sum()),
                          'onset_dates': data.index[data.recession_onset.eq(1)].strftime('%Y-%m-%d').tolist(),
                         'targets': {}}
    for h in (6, 12):
        col = f'recession_next_{h}m'
        eligible = data.loc[data.features_complete, col].dropna()
        audit['analysis']['targets'][col] = {'eligible_complete_rows': len(eligible), 'positive': int(eligible.sum()), 'negative': int((eligible == 0).sum())}
    monthly.to_csv(OUT / 'monthly_raw.csv', date_format='%Y-%m-%d')
    data.to_csv(OUT / 'macro_monthly.csv', date_format='%Y-%m-%d')
    data.loc[data.features_complete].to_csv(OUT / 'macro_complete.csv', date_format='%Y-%m-%d')
    (OUT / 'preparation_report.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit['analysis'], indent=2))
    print(f'Outputs saved to {OUT}')
    print('No imputation or scaling applied. Preserve calendar for forecasting.')


if __name__ == '__main__':
    main()
