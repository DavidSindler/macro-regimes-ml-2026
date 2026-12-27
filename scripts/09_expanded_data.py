# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 09: expanded monthly macro-financial data and coverage audit.

No estimation, interpolation, backward filling, or replacement of Stages 00–08.
Run from project root: python scripts/09_expanded_data.py
Offline/repeat: python scripts/09_expanded_data.py --offline

Original-provider sources: BLS API, Census API (optional Census key), Chicago Fed
NFCI (direct CSV), DOL weekly claims (manual import). See --instructions.
API credentials are environment variables only; never saved or printed.
Before model fitting/publication, resolve original FRED data permissions and
review direct-provider terms. A partial data collection is explicitly reported.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START, END = "1970-01-01", "2025-12-01"
COLLECT_FROM, COLLECT_TO = 1954, 2025
BLS_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
BLS_ID = "CES0000000001"  # Total nonfarm employees, seasonally adjusted, thousands.
CENSUS_URL = "https://api.census.gov/data/timeseries/eits/resconst"
NFCI_URLS = [
    "https://api.data.chicagofed.org/NFCI/nfci-data-series-csv.csv",
    "https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv",
]
DOL_PAGE = "https://oui.doleta.gov/unemploy/claims.asp"
CENSUS_PAGE = "https://www.census.gov/construction/nrc/data/series.html"
NFCI_PAGE = "https://www.chicagofed.org/research/data/nfci/current-data"

BASE = ["inflation_yoy", "unemployment", "industrial_production_yoy",
        "fed_funds_rate", "yield_spread"]
DERIVED = ["unemployment_change_3m", "fed_funds_change_3m", "ip_growth_3m_ann"]
NEW = ["payroll_growth_yoy", "housing_starts_growth_yoy",
       "building_permits_growth_yoy", "initial_claims_growth_yoy", "nfci"]
GROUPS = {
    "original_5": BASE,
    "original_plus_momentum_8": BASE + DERIVED,
    "labor_housing_11": BASE + DERIVED + NEW[:3],
    "full_macro_financial_13": BASE + DERIVED + NEW,
}
SERIES = {
    "payroll": {"provider": "U.S. Bureau of Labor Statistics",
                "page": "https://data.bls.gov/timeseries/CES0000000001",
                "terms": "https://www.bls.gov/opub/copyright-information.htm",
                "frequency": "monthly", "unit": "thousands, SA", "id": BLS_ID},
    "housing_starts": {"provider": "U.S. Census Bureau / HUD", "page": CENSUS_PAGE,
                "terms": "https://www.census.gov/about/policies/citation.html",
                "frequency": "monthly", "unit": "thousands, SA annual rate", "id": "ASTARTS TOTAL yes"},
    "building_permits": {"provider": "U.S. Census Bureau / HUD", "page": CENSUS_PAGE,
                "terms": "https://www.census.gov/about/policies/citation.html",
                "frequency": "monthly", "unit": "thousands, SA annual rate", "id": "APERMITS TOTAL yes"},
    "initial_claims": {"provider": "U.S. Department of Labor, ETA", "page": DOL_PAGE,
                "terms": "https://www.dol.gov/general/aboutdol/copyright",
                "frequency": "weekly_saturday", "unit": "persons, national seasonally adjusted initial claims"},
    "nfci": {"provider": "Federal Reserve Bank of Chicago", "page": NFCI_PAGE,
                "terms": "https://www.chicagofed.org/utilities/legal-notices",
                "frequency": "weekly_friday", "unit": "index; tighter conditions positive"},
}
INSTRUCTIONS = """
STAGE 09: DATA COLLECTION INSTRUCTIONS
=====================================
Run: python scripts/09_expanded_data.py
Existing data/processed/macro_monthly.csv and monthly_raw.csv are read-only.

Automatically attempted: BLS total nonfarm payroll (unregistered BLS API, optional
BLS_API_KEY environment variable); Chicago Fed NFCI direct CSV.
Census API now requires a key: optionally set CENSUS_API_KEY in your terminal,
then rerun. Free key: https://api.census.gov/data/key_signup.html
No keys are stored in the repository. Housing sources:
https://www.census.gov/construction/nrc/data/series.html
Use total U.S., monthly, seasonally adjusted annual rates (NOT annual totals,
NOT single family, NOT unadjusted). If API is unavailable, download official
Housing Units Started and Housing Units Authorized in Permit-Issuing Places
workbooks and convert the total U.S. SAAR series to date,value CSVs.

Initial claims: open https://oui.doleta.gov/unemploy/claims.asp,
select National, 1967–2025 (or split periods if the site limits downloads),
Spreadsheet. Keep the date of the week ending Saturday and seasonally adjusted
initial claims (not continuing claims, not 4-week moving average, not NSA).
Convert to date,value CSV. Retain the original downloads privately and cite them.

Place manual date,value files in data/raw_expanded/manual/:
  payroll.csv          (monthly month-start dates, thousands SA)
  housing_starts.csv   (monthly month-start dates, thousands SAAR)
  building_permits.csv (monthly month-start dates, thousands SAAR)
  initial_claims.csv   (weekly week-ending Saturday, number of persons SA)
  nfci.csv             (weekly week-ending Friday, NFCI index, not ANFCI)
Example header: date,value
Dates must be YYYY-MM-DD or YYYY-MM for MONTHLY series. Weekly dates must be
YYYY-MM-DD and the correct week-ending weekday.
Do not place FRED exports in the manual directory. Use ORIGINAL provider data.
For each manual file, keep original source workbook/API export and retrieval date;
the script records the supplied normalized file's hash and import date, not the
original download date. Document actual retrieval dates in the paper.

Manual files have priority over previously downloaded series. Successful automatic
downloads are frozen in data/raw_expanded/snapshots and reused; do not delete or
overwrite them just to obtain a different vintage. --offline disables network.
Output remains useful when some providers are unavailable; missing sources are
reported and missing observations stay missing. Do NOT proceed with the full
13-variable model until coverage and source permissions are reviewed.
"""
def now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def fetch(url, post=None):
    """Small polite requests, bounded timeout, no retries on permanent HTTP errors."""
    headers = {"User-Agent": "Academic macroeconomic data analysis (HEC Lausanne)",
               "Accept": "application/json,text/csv,*/*"}
    if post is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=post, headers=headers)
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                if not data:
                    raise ValueError("Empty provider response.")
                return data
        except urllib.error.HTTPError as e:
            # Do not log request URL (may contain an API key).
            if e.code not in (429, 500, 502, 503, 504) or attempt == 1:
                raise RuntimeError(f"Provider returned HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 1:
                raise RuntimeError("Provider connection failed or timed out") from None
        time.sleep(2)

def standardize(raw, name):
    """Strictly validate a single input series. Do not silently drop bad rows."""
    if list(raw.columns) != ["date", "value"]:
        raise ValueError("Expected exactly two columns in order: date,value")
    d = raw.copy()
    freq = SERIES[name]["frequency"]
    dates = d["date"].astype(str).str.strip()
    if freq == "monthly":
        valid = dates.str.fullmatch(r"\d{4}-\d{2}(-01)?")
    else:
        valid = dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    if not valid.all():
        raise ValueError("Invalid date format/month-start. See --instructions.")
    d["date"] = pd.to_datetime(dates.str.replace(r"^(\d{4}-\d{2})$", r"\1-01", regex=True),
                               format="%Y-%m-%d", errors="raise")
    if freq == "monthly" and not d.date.dt.is_month_start.all():
        raise ValueError("Monthly dates must be month starts.")
    if freq.startswith("weekly"):
        weekday = 4 if freq == "weekly_friday" else 5
        if not d.date.dt.dayofweek.eq(weekday).all():
            raise ValueError(f"{name}: all weeks must end on {'Friday' if weekday == 4 else 'Saturday'}.")
    vs = d["value"].astype(str).str.replace(",", "", regex=False).str.strip()
    d["value"] = pd.to_numeric(vs.replace({"": np.nan, ".": np.nan, "nan": np.nan,
                                          "N/A": np.nan, "NA": np.nan}), errors="raise")
    if np.isinf(d.value).any() or d.date.duplicated().any():
        raise ValueError("Infinite values or duplicate dates.")
    if name != "nfci" and d.value.dropna().le(0).any():
        raise ValueError("A level series contains nonpositive values.")
    d = d[d.date.between(f"{COLLECT_FROM}-01-01", f"{COLLECT_TO}-12-31")].sort_values("date")
    if d.value.notna().sum() == 0:
        raise ValueError("No valid observations in 1954–2025.")
    return d.reset_index(drop=True)

def bls_download(payload_dir):
    records, files = [], []
    payload_dir.mkdir(parents=True, exist_ok=True)
    for start in range(COLLECT_FROM, COLLECT_TO + 1, 10):
        end = min(start + 9, COLLECT_TO)
        p = payload_dir / f"bls_payroll_{start}_{end}.json"
        if p.exists():
            obj = json.loads(p.read_bytes())
        else:
            body = {"seriesid": [BLS_ID], "startyear": str(start), "endyear": str(end)}
            if os.environ.get("BLS_API_KEY"):
                body["registrationkey"] = os.environ["BLS_API_KEY"]
            obj = json.loads(fetch(BLS_URL, json.dumps(body).encode()))
            if obj.get("status") != "REQUEST_SUCCEEDED":
                raise ValueError(f"BLS request {start}–{end} failed; check limits/API key.")
        if obj.get("status") != "REQUEST_SUCCEEDED":
            raise ValueError(f"Cached BLS response {start}–{end} not successful.")
        series = [s for s in obj["Results"]["series"] if s["seriesID"] == BLS_ID]
        if len(series) != 1:
            raise ValueError("Unexpected BLS series ID.")
        chunk = [dict(date=f"{r['year']}-{r['period'][1:]}-01", value=r["value"])
                 for r in series[0]["data"] if re.fullmatch(r"M(0[1-9]|1[0-2])", r["period"])]
        if not chunk:
            raise ValueError(f"BLS returned no monthly payroll records for {start}–{end}.")
        date_years = {int(r["date"][:4]) for r in chunk}
        if date_years != set(range(start, end + 1)):
            raise ValueError(f"BLS response for {start}–{end} missing one or more requested years.")
        if not p.exists():
            write_json(p, obj)  # API response only, never request credentials.
            time.sleep(.2)
        records.extend(chunk)
        files.append(p.name)
    return pd.DataFrame(records), BLS_URL, files

def census_download(name, payload_dir):
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise RuntimeError("CENSUS_API_KEY not set; see --instructions for official spreadsheet fallback.")
    category = "ASTARTS" if name == "housing_starts" else "APERMITS"
    payload_dir.mkdir(parents=True, exist_ok=True)
    p = payload_dir / f"census_{name}.json"
    if p.exists():
        obj = json.loads(p.read_bytes())
    else:
        params = {"get": "cell_value,category_code,data_type_code,seasonally_adj,error_data",
                  "for": "us:*", "time": "from 1959-01 to 2025-12",
                  "category_code": category, "data_type_code": "TOTAL",
                  "seasonally_adj": "yes", "error_data": "no", "key": key}
        obj = json.loads(fetch(CENSUS_URL + "?" + urllib.parse.urlencode(params)))
    if not isinstance(obj, list) or len(obj) < 2:
        raise ValueError("Census returned no usable rows.")
    d = pd.DataFrame(obj[1:], columns=obj[0])
    required = {"cell_value", "category_code", "data_type_code", "seasonally_adj", "error_data", "time"}
    if not required.issubset(d.columns):
        raise ValueError("Unexpected Census schema.")
    if "us" not in d or not d["us"].astype(str).eq("1").all():
        raise ValueError("Census response does not exclusively identify the United States.")
    if not (d.category_code.eq(category) & d.data_type_code.eq("TOTAL")
            & d.seasonally_adj.str.lower().eq("yes") & d.error_data.str.lower().eq("no")).all():
        raise ValueError("Census category/adjustment validation failed.")
    if not d.time.astype(str).str.fullmatch(r"\d{4}-\d{2}").all():
        raise ValueError("Census response includes non-monthly dates.")
    out = d.rename(columns={"time": "date", "cell_value": "value"})[["date","value"]]
    if not p.exists():
        write_json(p, obj)
    return out, CENSUS_URL, [p.name]

def nfci_download(payload_dir):
    payload_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in NFCI_URLS:
        try:
            blob = fetch(url)
            d = pd.read_csv(io.BytesIO(blob))
            clean = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in d.columns}
            date_col = next((clean[c] for c in ("fridayofweek", "date", "weekending", "observationdate") if c in clean), None)
            if date_col is None or "nfci" not in clean:
                raise ValueError("NFCI/date columns could not be recognized.")
            date = pd.to_datetime(d[date_col], errors="raise", format="mixed").dt.strftime("%Y-%m-%d")
            out = pd.DataFrame({"date": date, "value": d[clean["nfci"]]})
            out = standardize(out, "nfci")
            p = payload_dir / "chicago_nfci_source.csv"
            p.write_bytes(blob)
            return out, url, [p.name]
        except Exception as e:
            errors.append(str(e)[:160])
    raise RuntimeError("Chicago Fed direct CSV unavailable or format changed; download manually. " + "; ".join(errors))

def collect(name, raw_root, offline):
    """Manual files override frozen snapshots. Every successful series is hashed."""
    manual = raw_root / "manual" / f"{name}.csv"
    snapshots = raw_root / "snapshots"
    payloads = raw_root / "provider_responses"
    snapshots.mkdir(parents=True, exist_ok=True)
    cached = snapshots / f"{name}.csv"
    meta = snapshots / f"{name}.json"
    record = dict(SERIES[name])
    record["series"] = name
    try:
        if manual.exists():
            d = standardize(pd.read_csv(manual, dtype=str), name)
            record.update(method="manual_original_provider_import", source_url=record["page"],
                          input_file=str(manual.relative_to(raw_root)), sha256=digest(manual),
                          imported_utc=now(),
                          original_retrieval_date="Student must record from original source/download.")
        elif cached.exists():
            if not meta.exists():
                raise ValueError("Cached snapshot missing provenance JSON; restore paired files.")
            saved = json.loads(meta.read_text())
            if saved.get("sha256") != digest(cached):
                raise ValueError("Frozen snapshot hash mismatch; restore original file.")
            d = standardize(pd.read_csv(cached, dtype=str), name)
            record.update(saved)
            record["method"] = "frozen_automatic_snapshot"
        elif offline:
            raise RuntimeError("No local snapshot (offline mode).")
        elif name == "initial_claims":
            raise RuntimeError("Manual DOL claims export required; see --instructions.")
        else:
            if name == "payroll":
                raw, url, files = bls_download(payloads)
            elif name == "nfci":
                raw, url, files = nfci_download(payloads)
            else:
                raw, url, files = census_download(name, payloads)
            d = standardize(raw.assign(date=raw.date.astype(str)), name)
            d.to_csv(cached, index=False, date_format="%Y-%m-%d")
            record.update(method="automatic_original_provider", source_url=url,
                          input_file=str(cached.relative_to(raw_root)), sha256=digest(cached),
                          retrieved_utc=now(), provider_payloads=files,
                          payload_sha256={f: digest(payloads/f) for f in files})
            write_json(meta, record)
        valid = d.loc[d.value.notna(),"date"]
        record.update(status="available", first_valid=str(valid.min().date()),
                      last_valid=str(valid.max().date()), valid_observations=int(len(valid)),
                      missing_source_values=int(d.value.isna().sum()))
        return d, record
    except Exception as e:
        # Never substitute a similar-looking data series or unverified download.
        msg = str(e).replace(os.environ.get("CENSUS_API_KEY") or "\0", "[redacted]") \
                    .replace(os.environ.get("BLS_API_KEY") or "\0", "[redacted]")
        record.update(status="unavailable", reason=msg[:300])
        return None, record

def monthly_series(d, name, calendar):
    if d is None:
        return pd.Series(np.nan, index=calendar, name=name), None
    s = d.set_index("date").value.sort_index()
    freq = SERIES[name]["frequency"]
    if freq == "monthly":
        return s.reindex(calendar).rename(name), None
    # Require every scheduled week-ending date in the calendar month. No interpolation.
    day = "W-FRI" if freq == "weekly_friday" else "W-SAT"
    weeks = pd.date_range(calendar[0], calendar[-1] + pd.offsets.MonthEnd(), freq=day)
    expected = pd.Series(1, index=weeks).resample("MS").sum().reindex(calendar)
    count = s.resample("MS").count().reindex(calendar, fill_value=0)
    value = s.resample("MS").mean().reindex(calendar).where(count.eq(expected))
    return value.rename(name), count.rename(f"{name}_weeks_observed")

def growth(s, lag=12):
    return 100 * (s / s.shift(lag) - 1)

def date_str(x):
    return str(x.date()) if pd.notna(x) else None

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root if script is not in scripts/.")
    parser.add_argument("--offline", action="store_true", help="Use manual inputs and cached snapshots only.")
    parser.add_argument("--instructions", action="store_true", help="Show manual collection instructions and exit.")
    args = parser.parse_args()
    if args.instructions:
        print(INSTRUCTIONS)
        return
    root = args.root.resolve()
    baseline_path = root/"data"/"processed"/"macro_monthly.csv"
    raw_monthly_path = root/"data"/"processed"/"monthly_raw.csv"
    if not baseline_path.is_file() or not raw_monthly_path.is_file():
        parser.error("Stage 01 output missing. Place script in project scripts/ or pass --root.")
    raw_root = root/"data"/"raw_expanded"
    tables = root/"output"/"extension"
    out_dir = root/"data"/"processed"
    for folder in (tables, out_dir, raw_root/"manual"):
        folder.mkdir(parents=True, exist_ok=True)
    (raw_root/"manual"/"INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    keep_hashes = {str(baseline_path):digest(baseline_path), str(raw_monthly_path):digest(raw_monthly_path)}
    base = pd.read_csv(baseline_path, parse_dates=["date"]).set_index("date").sort_index()
    raw = pd.read_csv(raw_monthly_path, parse_dates=["date"]).set_index("date").sort_index()
    cal = pd.date_range(START, END, freq="MS", name="date")
    if not base.index.equals(cal):
        raise ValueError("Unexpected baseline calendar; expected uninterrupted Jan 1970–Dec 2025.")
    if not raw.index.is_unique or not raw.index.equals(pd.date_range("1969-01-01",END,freq="MS",name="date")):
        raise ValueError("Unexpected stage 01 raw calendar.")
    if not set(BASE + ["recession","recession_onset"]).issubset(base.columns):
        raise ValueError("Missing original feature or target fields.")
    if not base.recession.isin([0,1]).all():
        raise ValueError("Invalid recession status.")
    panel = base.copy()
    # Use the 1969 pre-sample observations for backward-looking transformations.
    panel["unemployment_change_3m"] = raw.UNRATE.diff(3).reindex(cal)
    panel["fed_funds_change_3m"] = raw.FEDFUNDS.diff(3).reindex(cal)
    panel["ip_growth_3m_ann"] = (400 * np.log(raw.INDPRO / raw.INDPRO.shift(3))).reindex(cal)
    # Exact linear combination of inflation & policy rate: exploratory only,
    # deliberately excluded from primary PCA/model feature group to avoid duplication.
    panel["real_fed_funds_proxy"] = panel.fed_funds_rate - panel.inflation_yoy
    full_calendar = pd.date_range(f"{COLLECT_FROM}-01-01",END,freq="MS",name="date")
    levels = pd.DataFrame(index=full_calendar)
    records, weekly_counts = [], {}
    for name in SERIES:
        d, record = collect(name, raw_root, args.offline)
        s, counts = monthly_series(d, name, full_calendar)
        levels[name] = s
        if counts is not None:
            weekly_counts[counts.name] = counts
        records.append(record)
        print(f"{name:20s}: {record['status']}"
              + (f" {record['first_valid']} to {record['last_valid']}" if d is not None else f" — {record['reason']}"),
              flush=True)
    panel["payroll_growth_yoy"] = growth(levels.payroll).reindex(cal)
    panel["housing_starts_growth_yoy"] = growth(levels.housing_starts).reindex(cal)
    panel["building_permits_growth_yoy"] = growth(levels.building_permits).reindex(cal)
    panel["initial_claims_growth_yoy"] = growth(levels.initial_claims).reindex(cal)
    panel["nfci"] = levels.nfci.reindex(cal)
    # Same-calendar all-origins target, without "known expansion" conditioning.
    onset = panel.recession_onset
    for h in (6,12):
        future = pd.concat([onset.shift(-j) for j in range(1,h+1)], axis=1)
        panel[f"recession_onset_next_{h}m_all"] = future.max(axis=1).where(
            future.notna().all(axis=1)).astype("Int64")
    features = BASE + DERIVED + NEW + ["real_fed_funds_proxy"]
    if np.isinf(panel[features].to_numpy(dtype=float)).any():
        raise ValueError("Infinite feature values: investigate source input.")
    # All pre-existing columns must be byte-for-byte unchanged as files and identical as values.
    pd.testing.assert_frame_equal(panel[base.columns], base)
    coverage = []
    for c in features:
        s = panel[c]
        valid = s.dropna()
        coverage.append({"feature":c,"valid_months":int(s.notna().sum()),
                         "missing_months":int(s.isna().sum()),
                         "coverage_percent":round(100*s.notna().mean(),2),
                         "first_valid":date_str(valid.index.min()),"last_valid":date_str(valid.index.max()),
                         "missing_months_since_first":int(s.loc[valid.index.min():].isna().sum()) if len(valid) else None})
    groups = []
    for group, cols in GROUPS.items():
        complete = panel[cols].notna().all(axis=1)
        panel[f"complete_{group}"] = complete
        first = panel.index[complete].min()
        for start in ["1970-01-01","1971-01-01","1972-01-01","1990-01-01"]:
            mask = panel.index >= start
            observed = complete & mask
            rec = {"feature_set":group,"n_features":len(cols),"start_requested":start,
                   "calendar_months":int(mask.sum()),"complete_months":int(observed.sum()),
                   "first_complete":date_str(panel.index[observed].min()),
                   "last_complete":date_str(panel.index[observed].max()),
                   "recession_onsets_in_complete_months":int(panel.loc[observed,"recession_onset"].sum())}
            for h in (6,12):
                target = panel[f"recession_onset_next_{h}m_all"]
                # This is an observation-month coverage audit, NOT final forecast eligibility.
                elig = observed & target.notna()
                rec[f"labelled_months_{h}m_all"] = int(elig.sum())
                rec[f"positive_months_{h}m_all"] = int(target[elig].sum())
            groups.append(rec)
    availability = []
    for name in SERIES:
        s = levels[name].dropna()
        availability.append({"source_series":name,"first_complete_month":date_str(s.index.min()),
                             "last_complete_month":date_str(s.index.max()),"valid_months_1954_2025":len(s),
                             "valid_months_before_1970":int((s.index < START).sum())})
    pd.DataFrame(coverage).to_csv(tables/"stage09_feature_coverage.csv", index=False)
    pd.DataFrame(groups).to_csv(tables/"stage09_sample_comparison.csv", index=False)
    pd.DataFrame(availability).to_csv(tables/"stage09_source_coverage.csv", index=False)
    levels.join(pd.DataFrame(weekly_counts)).to_csv(out_dir/"expanded_source_monthly.csv", date_format="%Y-%m-%d")
    panel.to_csv(out_dir/"macro_monthly_expanded.csv", date_format="%Y-%m-%d")
    manifest = {"created_utc":now(),"sources":records,
                "baseline_source":"Archived Stage 01 FRED-derived data.",
                "warning":"Collection and coverage audit; original data vintages preserved.",
                "baseline_file_sha256":digest(baseline_path),
                "raw_monthly_file_sha256":digest(raw_monthly_path)}
    write_json(raw_root/"stage09_source_manifest.json", manifest)
    full = panel.complete_full_macro_financial_13
    report = {"analysis_start":START,"analysis_end":END,"calendar_months":len(panel),
              "available_new_sources":[r["series"] for r in records if r["status"]=="available"],
              "unavailable_new_sources":[r["series"] for r in records if r["status"]!="available"],
              "original_complete_months":int(panel.complete_original_5.sum()),
              "derived_complete_months":int(panel.complete_original_plus_momentum_8.sum()),
              "full_complete_months":int(full.sum()),
              "first_full_complete":date_str(panel.index[full].min()),
              "last_full_complete":date_str(panel.index[full].max()),
              "full_group_has_observations":bool(full.any()),
              "full_group_approval":"Not used in the paper: three originally intended series are unavailable.",
              "features_by_group":GROUPS,
              "pre_1970":"Additional source levels collected back as far as available, but baseline panel remains 1970–2025. A 1955 baseline requires separate re-acquisition of all original series.",
              "limitations":["Latest-vintage observations, not historical releases.",
                             "Weekly averages require all scheduled week-ending observations.",
                             "New features not imputed or scaled; no predictive model fitted.",
                             "Monthly label coverage does not establish eligible forecast origins; apply conservative lags at modelling stage.",
                             "NFCI is an estimated historical index with revisions and changing information set.",
                             "Real-rate proxy is an ex-post approximation, excluded from main feature group."]}
    write_json(tables/"stage09_report.json", report)
    for path, value in keep_hashes.items():
        if digest(Path(path)) != value:
            raise AssertionError("Original Stage 01 source changed unexpectedly.")
    print("\nOriginal vs expanded coverage (on same monthly calendar):")
    print(pd.DataFrame(coverage)[["feature","valid_months","missing_months","first_valid"]].to_string(index=False))
    print(f"\nOriginal five-feature complete months: {report['original_complete_months']}")
    print(f"Full 13-feature complete months: {report['full_complete_months']}")
    if report["unavailable_new_sources"]:
        print("PARTIAL COLLECTION — see --instructions and stage09_source_manifest.json.")
    else:
        print("All five sources obtained. Review completeness before selecting a model.")
    print("Coverage audit saved in:", tables)

if __name__ == "__main__":
    main()
