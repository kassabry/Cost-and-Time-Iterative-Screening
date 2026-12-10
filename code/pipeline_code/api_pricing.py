"""
api_pricing.py - builds the `api_callback` used by PipelineRunner.run_full_pipeline.

The callback has the signature the pipeline already expects:
    callback(bo_df, random_df) -> (priced_bo_df, priced_random_df)

It queries Chemspace for the SMILES chosen in Stage 1 and overwrites
config.price_column with the live price, so Stage 2 selects using real prices.

Choices made here (all can be changed from the CLI):
  * Not found / unpriced molecules -> price set to NaN by default ('drop'),
    and Stage 2 already drops NaN prices, so you can't buy what you can't order.
    'keep' keeps the dataset price instead (useful for benchmarking).
  * Water filler rows (SMILES 'O') are never sent to the API.
  * Responses are cached in <checkpoint_dir>/api_responses.jsonl, so a molecule
    is queried at most once per run and an HTCondor restart (exit 85) does not
    query everything again.
  * The original price is kept in '<price_column>_dataset' for comparison.
"""

import os
import sys

import numpy as np
import pandas as pd

_API_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api_code")


def _import_chemspace(api_code_dir=None):
    path = os.path.abspath(api_code_dir or _API_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    import chemspace_api
    return chemspace_api


def make_chemspace_callback(api_key, checkpoint_dir, smiles_column, price_column,
                            pack_mg=None, prefer_in_stock=False, missing="drop",
                            categories=("CSSS", "CSMS"), price_random=True,
                            api_code_dir=None, verbose=True, diversity_cost=None,
                            sleep=None):
    """
    diversity_cost: if given, rows already priced at exactly this value are treated as
    in-house diversity-set molecules and are neither queried nor re-priced. The pipeline's
    sample_diversity_simulation() marks those rows only by setting price == this value
    (there is no flag column), so without this guard a vendor price would overwrite the
    cheap in-house cost. Harmless today because _initialize_diversity_set() is commented
    out in initialize_experiment.py, but needed the moment it is re-enabled.
    """
    if missing not in ("drop", "keep"):
        raise ValueError("missing must be 'drop' or 'keep'")
    cs = _import_chemspace(api_code_dir)
    kw = {} if sleep is None else {"sleep": sleep}
    client = cs.ChemspaceClient(api_key, categories=categories, verbose=verbose, **kw)
    raw_path = os.path.join(checkpoint_dir, "api_responses.jsonl")
    cache = cs.read_raw_jsonl(raw_path)      # resume-safe

    def _price(df, label):
        if df is None or len(df) == 0:
            return df
        df = df.copy()
        smi_all = df[smiles_column].astype(str)
        # never send: water filler, and in-house rows (flat diversity cost / vendor 'In-house')
        protected = smi_all == "O"
        if diversity_cost is not None:
            protected |= np.isclose(pd.to_numeric(df[price_column], errors="coerce").fillna(-1),
                                    float(diversity_cost))
        if "vendor" in df.columns:
            protected |= df["vendor"].astype(str).str.lower().eq("in-house")
        query = [s for s in smi_all[~protected].unique()]
        client.search_many(query, raw_outfile=raw_path, cache=cache)

        sub_cache = {s: cache[s] for s in query if s in cache}
        chosen = cs.select_price(cs.responses_to_offers_df(sub_cache, categories),
                                 pack_mg=pack_mg, prefer_in_stock=prefer_in_stock)
        lookup = chosen.set_index("query_smiles") if len(chosen) else None

        if f"{price_column}_dataset" not in df.columns:
            df[f"{price_column}_dataset"] = df[price_column]
        smi = smi_all
        if lookup is not None:
            df["api_price"] = smi.map(lookup["priceUsd"])
            df["api_time_days"] = smi.map(lookup["time_days"])
            df["api_csId"] = smi.map(lookup["csId"])
            df["api_vendor"] = smi.map(lookup["vendor"])
            df["api_pack_mg"] = smi.map(lookup["pack_mg"])
        else:
            for c in ["api_price", "api_time_days", "api_csId", "api_vendor", "api_pack_mg"]:
                df[c] = np.nan
        found = df["api_price"].notna() & ~protected
        df["api_found"] = found
        if missing == "drop":
            # protected rows keep their own price; everything else takes the API price (NaN if none)
            df[price_column] = np.where(protected, df[price_column], df["api_price"])
        else:
            df[price_column] = np.where(found, df["api_price"], df[price_column])
        df = df.drop(columns=["api_price"])

        n = int((~protected).sum())
        if verbose:
            print(f"API pricing [{label}]: {int(found.sum())}/{n} priced; "
                  f"{n - int(found.sum())} not found "
                  f"({'dropped' if missing == 'drop' else 'kept dataset price'}); "
                  f"{int(protected.sum())} not queried (water/in-house)")
        return df

    def callback(bo_df, random_df):
        priced_bo = _price(bo_df, "bo")
        priced_random = _price(random_df, "random") if price_random else random_df
        # Same file names Stage2Runner.load_priced_data looks for, so --mode stage2 can reuse them
        priced_bo.to_csv(os.path.join(checkpoint_dir, "priced_bo_results.csv"), index=False)
        if priced_random is not None:
            priced_random.to_csv(os.path.join(checkpoint_dir, "priced_random_results.csv"), index=False)
        return priced_bo, priced_random

    return callback
