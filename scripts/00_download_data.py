# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Download FRED CSV snapshots without an API key.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import io
import json
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
SERIES = {'CPIAUCSL':'monthly', 'UNRATE':'monthly', 'INDPRO':'monthly',
          'FEDFUNDS':'monthly', 'GS10':'monthly', 'TB3MS':'monthly', 'T10Y2Y':'daily', 'USREC':'monthly'}
START, END = '1969-01-01', '2025-12-31'
URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv'

def download(series):
    import requests  # Only needed for explicit live acquisition; offline needs no network library.
    for attempt in range(3):
        try:
            response = requests.get(URL, params={'id':series,'cosd':START,'coed':END}, timeout=60)
            response.raise_for_status()
            df = pd.read_csv(io.StringIO(response.text))
            if series not in df or len(df.columns) != 2:
                raise ValueError(f'Unexpected CSV format for {series}')
            df = df.rename(columns={df.columns[0]:'date'})
            df['date'] = pd.to_datetime(df['date'], errors='raise')
            df[series] = pd.to_numeric(df[series], errors='coerce')
            df = df.loc[df.date.between(START, END)].sort_values('date')
            if df.empty or df[series].notna().sum() == 0 or df.date.duplicated().any():
                raise ValueError(f'Invalid observations for {series}')
            return df, response.url
        except (requests.RequestException, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f'Download failed: {series}') from exc
            time.sleep(2**attempt)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Validate the archived snapshots without downloading.")
    args = parser.parse_args()
    if args.offline:
        manifest = json.loads((RAW / "download_manifest.json").read_text())
        by_series = {row["series"]: row for row in manifest}
        for series in SERIES:
            data = pd.read_csv(RAW / f"{series}.csv")
            if set(data.columns) != {"date", series} or data.date.duplicated().any():
                raise ValueError(f"{series}: invalid archived snapshot")
            rec = by_series[series]
            if len(data) != rec["rows"] or int(data[series].isna().sum()) != rec["missing"]:
                raise ValueError(f"{series}: archived snapshot does not match manifest")
            print(f"{series}: verified {len(data)} archived observations")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    records = []
    for series, frequency in SERIES.items():
        df, url = download(series)
        path = RAW / f'{series}.csv'
        df.to_csv(path, index=False, date_format='%Y-%m-%d')
        valid = df.loc[df[series].notna(), 'date']
        record = {'series':series,'frequency':frequency,'source_url':url,
                  'rows':len(df),'missing':int(df[series].isna().sum()),
                  'first_valid':str(valid.min().date()),'last_valid':str(valid.max().date()),
                  'retrieved_utc':datetime.now(timezone.utc).isoformat()}
        records.append(record)
        print(f"{series}: {len(df)} rows; {record['missing']} missing; {record['first_valid']} to {record['last_valid']}")
    (RAW/'download_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    print('All eight series downloaded. Inspect coverage before cleaning.')

if __name__ == '__main__':
    main()
