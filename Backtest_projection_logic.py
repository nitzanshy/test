import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import warnings

# --- 1. ROBUST IMPORTS ---
try:
    # Core Logic
    import financial_logic as fin
    from config_and_utils_Refactored import *
    
    # Import specific engines from the main script
    try:
        from analysis_Refactored_V3 import (
            generate_market_forecasts, 
            calculate_fund_projections, 
            initialize_all_dynamic_menus
        )
    except ImportError:
        print("⚠️ Warning: Could not import analysis engines directly. Checking local namespace...")
        pass

    print("✅ Successfully imported financial engines.")
except ImportError as e:
    print(f"❌ CRITICAL ERROR: Could not import required modules. {e}")
    exit(1)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- 2. CONFIGURATION & CONSTANTS ---
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
# !!! ACTIVATING HELL SCENARIO MODE !!!
# FUND_PRICES_FILE = os.path.join(DATA_DIR, "fund_daily_prices.parquet")      <-- COMMENT THIS
# FACTOR_PRICES_FILE = os.path.join(DATA_DIR, "factor_daily_prices.parquet")  <-- COMMENT THIS
# HISTORICAL_RF_FILE = os.path.join(DATA_DIR, "monthly_rf_rates.parquet")     <-- COMMENT THIS

# USE SYNTHETIC FILES
print("🔥🔥🔥 WARNING: RUNNING IN SYNTHETIC 'HELL SCENARIO' MODE 🔥🔥🔥")
FUND_PRICES_FILE = os.path.join(DATA_DIR, "synthetic_fund_daily_prices.parquet")
FACTOR_PRICES_FILE = os.path.join(DATA_DIR, "synthetic_factor_daily_prices.parquet")
HISTORICAL_RF_FILE = os.path.join(DATA_DIR, "synthetic_monthly_rf_rates.parquet")


FUND_METADATA_FILE = os.path.join(DATA_DIR, "fund_metadata.parquet")

# --- Manual Definitions ---
DEFAULT_T_STAT_THRESHOLD = 1.5
DEFAULT_CONFIDENCE_STEEPNESS = 2.0
DEFAULT_MIN_LOOKBACK_MONTHS = 36 

# --- BACKTEST SETTINGS ---
# We test quarterly snapshots. 
# Note: We stop at 2025-09-30 because we need 3 months of FUTURE data to validate.
VINTAGES_TO_TEST = [
    "2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31",
    "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
    "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
    "2025-03-31", "2025-06-30", "2025-09-30" 
]
FORWARD_WINDOW_MONTHS = 3

# --- 3. HELPER FUNCTIONS ---

def load_data():
    print("--- Loading Raw Data ---")
    if not os.path.exists(FUND_PRICES_FILE):
        print(f"❌ Error: File not found: {FUND_PRICES_FILE}")
        return None, None, None, None
        
    funds = pd.read_parquet(FUND_PRICES_FILE)
    meta = pd.read_parquet(FUND_METADATA_FILE)
    factors = pd.read_parquet(FACTOR_PRICES_FILE)
    rf = pd.read_parquet(HISTORICAL_RF_FILE)
    
    # Ensure types
    funds['date'] = pd.to_datetime(funds['date'])
    funds['fund_id'] = funds['fund_id'].astype(str)
    meta['fund_id'] = meta['fund_id'].astype(str)
    
    # Process factors into dictionary
    if isinstance(factors, pd.DataFrame):
        factors['date'] = pd.to_datetime(factors['date']) if 'date' in factors.columns else factors.index
        factors = factors.set_index('date') if 'date' in factors.columns else factors
        factor_dict = {col: factors[col].dropna() for col in factors.columns}
    
    return funds, meta, factor_dict, rf

def slice_data_for_vintage(vintage_date, funds_df, factor_dict, rf_df):
    ts = pd.Timestamp(vintage_date)
    
    # 1. Slice Funds
    sliced_funds = funds_df[funds_df['date'] <= ts].copy()
    
    # 2. Slice Factors
    sliced_factors = {}
    for k, v in factor_dict.items():
        sliced_factors[k] = v[v.index <= ts].copy()
        
    # 3. Slice RF
    sliced_rf = rf_df[rf_df.index <= ts].copy()
    
    return sliced_funds, sliced_factors, sliced_rf

def get_forward_returns(vintage_date, funds_df, top_10_ids, window_months=3):
    start_date = pd.Timestamp(vintage_date)
    end_date = start_date + pd.DateOffset(months=window_months)
    
    # --- FIX: Scan the full PATH (Start -> End) to detect Drawdowns ---
    # Use a buffer to ensure we catch prices near the start/end dates
    mask = (funds_df['date'] >= start_date - timedelta(days=5)) & \
           (funds_df['date'] <= end_date + timedelta(days=5)) & \
           (funds_df['fund_id'].isin(top_10_ids))
           
    subset = funds_df.loc[mask].copy().sort_values(['fund_id', 'date'])
    
    results = []
    
    for fid, group in subset.groupby('fund_id'):
        prices = group['price']
        if prices.empty: continue
        
        # 1. Point-to-Point Return
        ret = (prices.iloc[-1] / prices.iloc[0]) - 1
        
        # 2. Path-Dependent Max Drawdown
        rolling_max = prices.cummax()
        drawdown = (prices - rolling_max) / rolling_max
        max_dd = drawdown.min()
        
        results.append({'fund_id': fid, 'return': ret, 'max_drawdown': max_dd})
        
    if not results:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    df_res = pd.DataFrame(results).set_index('fund_id')
    return df_res['return'], df_res['max_drawdown']

# --- 4. MAIN BACKTEST ENGINE ---

def run_heavy_backtest():
    # --- INITIALIZE MENUS ---
    print("\nInitializing TASE Menus...")
    initialize_all_dynamic_menus()
    
    funds_raw, meta_raw, factors_raw, rf_raw = load_data()
    if funds_raw is None: return
    
    results_log = []
    
    print(f"\n========================================================")
    print(f"   STARTING HEAVY BACKTEST (Full Model Simulation)")
    print(f"   Vintages: {len(VINTAGES_TO_TEST)}")
    print(f"========================================================\n")

    for vintage in VINTAGES_TO_TEST:
        print(f"⏳ Processing Vintage: {vintage}...")
        
        # --- 1. TIME TRAVEL: Slice Data ---
        funds_curr, factors_curr, rf_curr = slice_data_for_vintage(vintage, funds_raw, factors_raw, rf_raw)
        
        if funds_curr.empty:
            print("   -> Skipping (No data)")
            continue

        # --- FIX: THE GHOST PROTOCOL (Survivorship Bias Correction) ---
        # Create a vintage-specific metadata df to include dead funds
        active_price_ids = set(funds_curr['fund_id'].unique())
        known_meta_ids = set(meta_raw['fund_id'].unique())
        ghost_ids = active_price_ids - known_meta_ids
        
        meta_vintage = meta_raw.copy()
        
        if ghost_ids:
            print(f"   -> 👻 Detected {len(ghost_ids)} 'Ghost Funds' (Prices exist, Metadata missing). Injecting...")
            ghost_rows = []
            median_fee = meta_raw['management_fee'].median()
            
            for gid in ghost_ids:
                ghost_rows.append({
                    'fund_id': gid,
                    'fund_name': f"Ghost Fund {gid}", 
                    'benchmark_menu_key': 'Default',   
                    'category': 'Unknown',             
                    'management_fee': median_fee,      
                    'return_ytd': 0.0,                 
                    'return_3y': 0.0
                })
            meta_vintage = pd.concat([meta_vintage, pd.DataFrame(ghost_rows)], ignore_index=True)
            
        # --- 2. RUN FULL ENGINE (Using meta_vintage) ---
        # A. Monthly Excess
        monthly_excess = fin.prepare_monthly_excess_returns(meta_vintage, funds_curr, factors_curr, rf_curr)
        
        if monthly_excess is None or monthly_excess.empty:
            print("   -> Skipping (Insufficient monthly data)")
            continue

        # B. Attribution
        # Using default lookback of 36 months to match "Full Model" criteria
        attr_df, _ = fin.run_performance_attribution(meta_vintage, monthly_excess)
        
        if attr_df is None or attr_df.empty:
            print("   -> Skipping (No funds qualified for attribution)")
            continue

        # C. Tactical & Advanced Metrics
        tact_df = fin.calculate_tactical_indicators(funds_curr)
        adv_df = fin.calculate_advanced_metrics(meta_vintage, funds_curr, rf_curr)
        
        # D. Merge
        merged = pd.merge(meta_vintage, attr_df, on='fund_id', how='inner')
        if tact_df is not None: merged = pd.merge(merged, tact_df, on='fund_id', how='left')
        if adv_df is not None: merged = pd.merge(merged, adv_df, on='fund_id', how='left')
        
        # E. Recalculate Exposures
        def get_exposure(w, assets):
            if isinstance(w, dict): return sum(w.get(k,0) for k in assets)
            return 0
        merged['stock_exposure'] = merged['benchmark_weights'].apply(lambda w: get_exposure(w, ALL_EQUITY_FACTORS)) * 100
        merged['currency_exposure'] = merged['benchmark_weights'].apply(lambda w: get_exposure(w, FX_FACTORS)) * 100
        
        # F. Risk Analysis
        risk_df = fin.run_risk_analysis(merged, ALL_EQUITY_FACTORS)
        
        # G. Smart Analysis (Scoring)
        final_df, _, _, _ = fin.run_smart_analysis(
            risk_df, 
            sentiment_map={}, # Empty map prevents look-ahead bias
            latest_data_date=pd.Timestamp(vintage),
            t_stat_threshold=DEFAULT_T_STAT_THRESHOLD,
            confidence_steepness=DEFAULT_CONFIDENCE_STEEPNESS
        )
        
        if final_df is None or final_df.empty:
            print("   -> No funds passed Full Model criteria.")
            continue

        # --- H. RUN PROJECTION ENGINE ---
        factors_curr_df = pd.DataFrame(factors_curr)
        
        # 1. Regime Detection
        factor_forecasts, regime_status = generate_market_forecasts(factors_curr_df)
        
        # 2. Monte Carlo Projections
        final_df = calculate_fund_projections(final_df, factor_forecasts, funds_curr)

        # --- 3. SELECTION & VALIDATION ---
        
        # UPDATED: Now checking ALL 4 strategies
        strategies = {
            'Balanced': 'final_rank_balanced',
            'Safety': 'final_rank_safety_focused',
            'Performance': 'final_rank_performance_focused',
            'Quality': 'final_rank_quality_focused'
        }
        
        # Calculate Benchmark (Universe Median)
        all_ids = final_df['fund_id'].tolist()
        # FIX: Unpack the tuple (Returns, Drawdowns). We ignore drawdowns (_) for the benchmark.
        all_returns, _ = get_forward_returns(vintage, funds_raw, all_ids, FORWARD_WINDOW_MONTHS)
        
        if all_returns.empty:
            print("   -> Skipping validation (No future data found)")
            continue
            
        benchmark_return = all_returns.median()
        print(f"   -> Universe Median Return (Next 3M): {benchmark_return:.2%}")

        for strat_name, rank_col in strategies.items():
            if rank_col not in final_df.columns: continue
            
            # Sort full universe by rank (1 is best)
            sorted_df = final_df.sort_values(rank_col, ascending=True)
            
            # --- A. ORIGINAL LOGIC: Top 10 Picks (Primary Validation) ---
            top_10_df = sorted_df.head(10)
            top_ids = top_10_df['fund_id'].tolist()
            
            # 1. Projected Return
            avg_projected = top_10_df['3m median projection %'].mean() / 100.0
            
            # 2. Actual Return & Risk (Path Aware)
            realized_returns, realized_drawdowns = get_forward_returns(vintage, funds_raw, top_ids, FORWARD_WINDOW_MONTHS)
            
            if not realized_returns.empty:
                avg_realized = realized_returns.mean()
                avg_drawdown = realized_drawdowns.mean()
                win_rate = (realized_returns > benchmark_return).mean()
                projection_error = avg_realized - avg_projected
                
                log_entry = {
                    'Vintage': vintage,
                    'Strategy': strat_name,
                    'Bucket': 'Top 10 Picks', # Explicit label
                    'Projected_Return': avg_projected,
                    'Actual_Return': avg_realized,
                    'Actual_Max_Drawdown': avg_drawdown, 
                    'Error_Gap': projection_error,
                    'Benchmark_Return': benchmark_return,
                    'Excess_Return': avg_realized - benchmark_return,
                    'Win_Rate_vs_Benchmark': win_rate,
                    'Regime': regime_status,
                    'Funds_Analyzed': len(final_df)
                }
                results_log.append(log_entry)

            # --- B. ADDED LOGIC: Decile Analysis (Monotonicity Test) ---
            # Analyze buckets 11-20, 21-30, etc. to see if quality degrades as expected
            for i in range(1, 5):
                start_rank = i * 10
                end_rank = (i + 1) * 10
                bucket_label = f"Rank {start_rank+1}-{end_rank}"
                
                # Slice the specific bucket
                bucket_df = sorted_df.iloc[start_rank:end_rank]
                
                if bucket_df.empty: continue
                
                b_ids = bucket_df['fund_id'].tolist()
                b_returns, b_drawdowns = get_forward_returns(vintage, funds_raw, b_ids, FORWARD_WINDOW_MONTHS)
                
                if not b_returns.empty:
                    log_entry = {
                        'Vintage': vintage,
                        'Strategy': strat_name,
                        'Bucket': bucket_label, # Tracks the tier
                        'Projected_Return': bucket_df['3m median projection %'].mean() / 100.0,
                        'Actual_Return': b_returns.mean(),
                        'Actual_Max_Drawdown': b_drawdowns.mean(),
                        'Error_Gap': 0.0, # Less relevant for buckets, but kept for schema consistency
                        'Benchmark_Return': benchmark_return,
                        'Excess_Return': b_returns.mean() - benchmark_return,
                        'Win_Rate_vs_Benchmark': (b_returns > benchmark_return).mean(),
                        'Regime': regime_status,
                        'Funds_Analyzed': len(final_df)
                    }
                    results_log.append(log_entry)
            
            print(f"      [{strat_name}] Act: {avg_realized:.2%} | Proj: {avg_projected:.2%} | Excess: {avg_realized - benchmark_return:.2%}")

    # --- 4. REPORTING ---
    if not results_log:
        print("❌ No results generated.")
        return

    res_df = pd.DataFrame(results_log)
    
    # Save to Excel
    output_file = f"Backtest_Full_Model_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
    with pd.ExcelWriter(output_file, engine='xlsxwriter') as writer:
        res_df.to_excel(writer, sheet_name='Detailed_Log', index=False)
        
        # Summary Pivot
        # Group by Strategy AND Bucket to see the "Staircase" effect
        pivot = res_df.groupby(['Strategy', 'Bucket']).agg({
            'Excess_Return': 'mean',          # Simplified to mean only
            'Actual_Return': 'mean',
            'Actual_Max_Drawdown': 'mean',
            'Win_Rate_vs_Benchmark': 'mean',
            'Error_Gap': 'mean'               # <--- Restored this
        })
        pivot.to_excel(writer, sheet_name='Summary_Stats')
        
    print(f"\n✅ Backtest Complete. Results saved to: {output_file}")
    print("\nSUMMARY PERFORMANCE:")
    print(pivot)

if __name__ == "__main__":
    run_heavy_backtest()