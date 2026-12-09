"""
chemspace_api.py - Python port of chemspace.sh (Chemspace exact-match search).

Mirrors the bash workflow:
  1. GET  https://api.chem-space.com/auth/token  (Bearer <API key>) -> access_token
  2. POST https://api.chem-space.com/v4/search/exact?shipToCountry=US&categories=CSSS,CSMS
     with multipart form field SMILES=<smiles>, one request per molecule
  3. Refresh the token every 3 hours (tokens expire after ~4 h)
  4. Sleep between requests to respect the ~40 req/min Chemspace limit
  5. Append each raw JSON response as one line to an output file (JSON Lines)

Differences from the bash script (deliberate):
  * The bash POST passed "$API_ENDPOINT" as a second URL to curl, so every line
    of the bash output had a 405 "Method Not Allowed" body appended to it (the
    reason parse_api_utils.py strips `bad_str`). This port only calls the search URL.
  * On 401 the token is refreshed immediately; on 429/5xx it backs off and retries.
  * Responses are also parsed here into a tidy offers table (all vendors/packs,
    pack sizes normalised to mg) and reduced to one price per molecule.

CLI (same flags as chemspace.sh, key is still a required argument):
  python chemspace_api.py -k <API_KEY> -f smiles.txt [-o responses.jsonl] [--parsed parsed.csv]
                          [--sleep 1.5]
"""

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests

TOKEN_URL = "https://api.chem-space.com/auth/token"
SEARCH_URL = "https://api.chem-space.com/v4/search/exact"

# CSSS - in-stock screening, CSMS - make-on-demand screening (same as chemspace.sh)
DEFAULT_CATEGORIES = ("CSSS", "CSMS")
TOKEN_REFRESH_SECONDS = 3 * 60 * 60   # bash script refreshes every 3 h for safety
# chemspace.sh slept 0.6 s, which is ~100 req/min, but its own comment documents the
# Chemspace limit as 40/min. 1.5 s == 40/min. Two-molecule tests never reveal the
# difference; a 250-molecule batch would run into 429s. Override with --sleep if your
# key's actual allowance is higher (429s are retried with backoff either way).
REQUEST_SLEEP_SECONDS = 1.5
UNIT_TO_MG = {"mg": 1.0, "g": 1000.0, "kg": 1e6, "ug": 1e-3}


class ChemspaceClient:
    def __init__(self, api_key, categories=DEFAULT_CATEGORIES, ship_to="US",
                 sleep=REQUEST_SLEEP_SECONDS, max_retries=5, timeout=60, verbose=True):
        if not api_key:
            raise ValueError("A Chemspace API key is required")
        self.api_key = api_key
        self.categories = tuple(categories)
        self.ship_to = ship_to
        self.sleep = sleep
        self.max_retries = max_retries
        self.timeout = timeout
        self.verbose = verbose
        self.session = requests.Session()
        self.token = None
        self.token_time = 0.0

    # ---- auth -------------------------------------------------------------
    def refresh_token(self):
        """
        Fetch an access token, retrying transient failures.

        Retried rather than raised immediately because the 3-hour mid-run refresh
        would otherwise kill a multi-hour job over one network blip. A 401/403
        (bad key) is not retried - that will never succeed.
        """
        backoff = 2.0
        last = None
        for _ in range(self.max_retries):
            try:
                r = self.session.get(TOKEN_URL, timeout=self.timeout,
                                     headers={"Accept": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
            except requests.RequestException as e:
                last = f"network error: {e}"
                time.sleep(backoff); backoff *= 2
                continue
            if r.status_code == 200:
                try:
                    self.token = r.json()["access_token"]
                except (ValueError, KeyError):
                    raise RuntimeError(f"Chemspace token response unparsable: {r.text[:300]}")
                self.token_time = time.time()
                if self.verbose:
                    print("Chemspace: obtained access token")
                return
            if r.status_code in (401, 403):
                raise RuntimeError(f"Chemspace rejected the API key ({r.status_code}): {r.text[:300]}")
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            time.sleep(backoff); backoff *= 2
        raise RuntimeError(f"Chemspace token request failed after {self.max_retries} attempts - {last}")

    def _ensure_token(self):
        if self.token is None or (time.time() - self.token_time) >= TOKEN_REFRESH_SECONDS:
            self.refresh_token()

    # ---- search -----------------------------------------------------------
    def search_exact(self, smiles):
        """Return the raw JSON dict for one SMILES (or an error dict)."""
        params = {"shipToCountry": self.ship_to, "categories": ",".join(self.categories)}
        backoff = 2.0
        for attempt in range(self.max_retries):
            self._ensure_token()
            try:
                # files= with (None, value) sends a plain multipart form field, i.e. curl -F "SMILES=..."
                r = self.session.post(SEARCH_URL, params=params, timeout=self.timeout,
                                      headers={"Accept": "application/json",
                                               "Authorization": f"Bearer {self.token}"},
                                      files={"SMILES": (None, smiles)})
            except requests.RequestException as e:
                time.sleep(backoff); backoff *= 2
                continue
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    # 200 with a non-JSON body: record it rather than crashing the run
                    return {"error": "non-JSON 200 response", "body": r.text[:500], "status": 200}
            if r.status_code == 401:            # token expired early
                self.token = None
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(backoff); backoff *= 2
                continue
            # 4xx other than 401/429: not retryable (e.g. unparsable SMILES)
            try:
                return {"error": r.json(), "status": r.status_code}
            except ValueError:
                return {"error": r.text[:500], "status": r.status_code}
        return {"error": "max retries exceeded", "status": None}

    def search_many(self, smiles_list, raw_outfile=None, cache=None):
        """
        Query each SMILES. `cache` (dict smiles->response) is consulted first and updated.
        Raw responses are appended to `raw_outfile` as JSON Lines: {"query": smi, "response": {...}}.
        """
        cache = {} if cache is None else cache
        todo = [s for s in dict.fromkeys(smiles_list) if s not in cache]
        if self.verbose:
            print(f"Chemspace: {len(smiles_list)} SMILES, {len(todo)} to query "
                  f"(~{len(todo) * self.sleep / 60:.1f} min minimum)")
        fh = open(raw_outfile, "a") if raw_outfile else None
        try:
            for n, smi in enumerate(todo, 1):
                resp = self.search_exact(smi)
                cache[smi] = resp
                if fh:
                    fh.write(json.dumps({"query": smi, "response": resp}) + "\n"); fh.flush()
                if self.verbose and (n % 50 == 0 or n == len(todo)):
                    print(f"  queried {n}/{len(todo)}")
                time.sleep(self.sleep)
        finally:
            if fh:
                fh.close()
        return cache


# ---- parsing ---------------------------------------------------------------
def response_to_offers(query_smiles, response, categories=DEFAULT_CATEGORIES):
    """Flatten one search response into rows: one row per (csId, vendor, pack)."""
    rows = []
    for item in (response or {}).get("items", []) or []:
        cs_id = item.get("csId", "")
        category = cs_id[:4]
        # API sometimes returns categories that were not requested (CSCS, CSMB, ...)
        if categories and category not in categories:
            continue
        for offer in item.get("offers", []) or []:
            for p in offer.get("prices", []) or []:
                uom = str(p.get("uom", "")).lower()
                if uom not in UNIT_TO_MG or p.get("priceUsd") is None:
                    continue
                rows.append({
                    "query_smiles": query_smiles,
                    "smiles": item.get("smiles"),
                    "csId": cs_id,
                    "category": category,
                    "vendor": offer.get("vendorName"),
                    "time_days": offer.get("leadTimeDays"),
                    "purity": offer.get("purity"),
                    "pack_mg": float(p["pack"]) * UNIT_TO_MG[uom],
                    "priceUsd": float(p["priceUsd"]),
                    "priceEur": float(p["priceEur"]) if p.get("priceEur") is not None else np.nan,
                })
    return rows


def responses_to_offers_df(cache, categories=DEFAULT_CATEGORIES):
    rows = []
    for smi, resp in cache.items():
        rows.extend(response_to_offers(smi, resp, categories))
    cols = ["query_smiles", "smiles", "csId", "category", "vendor", "time_days",
            "purity", "pack_mg", "priceUsd", "priceEur"]
    return pd.DataFrame(rows, columns=cols)


def select_price(offers_df, pack_mg=None, prefer_in_stock=False):
    """
    Reduce the offers table to one row per query SMILES.

    pack_mg:        price this pack size (mg). None -> each molecule's smallest available pack.
    prefer_in_stock: if True and any CSSS offer exists for a molecule, choose only among CSSS.
    Selection rule: cheapest priceUsd, ties broken by shorter lead time.
    """
    if offers_df.empty:
        return offers_df.copy()
    df = offers_df.copy()
    if pack_mg is not None:
        df = df[np.isclose(df["pack_mg"], float(pack_mg))]
    else:
        df = df[df["pack_mg"] == df.groupby("query_smiles")["pack_mg"].transform("min")]
    if prefer_in_stock:
        has_ss = df.groupby("query_smiles")["category"].transform(lambda c: (c == "CSSS").any())
        df = df[~has_ss | (df["category"] == "CSSS")]
    df = df.sort_values(["query_smiles", "priceUsd", "time_days"])
    return df.drop_duplicates("query_smiles", keep="first").reset_index(drop=True)


def read_raw_jsonl(path):
    """Load a raw response file written by search_many back into a cache dict."""
    cache = {}
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    cache[rec["query"]] = rec["response"]
    return cache


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chemspace exact search (port of chemspace.sh)")
    ap.add_argument("-k", "--key", required=True, help="Chemspace API key")
    ap.add_argument("-f", "--file", required=True, help="Input file, one SMILES per line")
    today = datetime.now().strftime("%m%d%Y")
    ap.add_argument("-o", "--outfile", default=f"api_responses/{today}/{today}_responses.jsonl")
    ap.add_argument("--parsed", default=None, help="Optional CSV of all parsed offers")
    ap.add_argument("--selected", default=None, help="Optional CSV with one chosen price per SMILES")
    ap.add_argument("--pack_mg", type=float, default=None)
    ap.add_argument("--prefer_in_stock", action="store_true")
    ap.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    ap.add_argument("--sleep", type=float, default=REQUEST_SLEEP_SECONDS,
                    help=f"seconds between requests (default {REQUEST_SLEEP_SECONDS} = 40/min)")
    args = ap.parse_args()

    with open(args.file) as f:
        # chemspace.sh reads whole lines; take the first whitespace token like parse_bad_responses does
        smiles = [ln.split()[0] for ln in f if ln.strip()]
    os.makedirs(os.path.dirname(args.outfile) or ".", exist_ok=True)

    cats = tuple(c.strip() for c in args.categories.split(",") if c.strip())
    client = ChemspaceClient(args.key, categories=cats, sleep=args.sleep)
    cache = client.search_many(smiles, raw_outfile=args.outfile, cache=read_raw_jsonl(args.outfile))
    offers = responses_to_offers_df(cache, cats)
    if args.parsed:
        offers.to_csv(args.parsed, index=False)
    chosen = select_price(offers, args.pack_mg, args.prefer_in_stock)
    if args.selected:
        chosen.to_csv(args.selected, index=False)
    missing = set(smiles) - set(chosen["query_smiles"]) if len(chosen) else set(smiles)
    print(f"Priced {len(chosen)}/{len(set(smiles))} unique SMILES; {len(missing)} not found / unpriced")
