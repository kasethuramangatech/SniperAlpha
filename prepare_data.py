import pandas as pd
import numpy as np
import os
import config as Config


# --- HELPERS ---

def _find_first_hit(prices, level, direction):
    """
    Scans a price array to find the first index where price crosses level.
    direction: 'above' (>= level) or 'below' (<= level)
    """
    if direction == 'above':
        hits = np.where(prices >= level)[0]
    elif direction == 'below':
        hits = np.where(prices <= level)[0]
    else:
        return float('inf')

    return hits[0] if len(hits) > 0 else float('inf')

def _generate_payoffs(df):
    """
    Calculates returns for long, short, do nothing decisions based on barriers reflecting volatility
    """
    opens, highs = df['Open'].values, df['High'].values
    lows, closes = df['Low'].values, df['Close'].values

    volatility = df['log_ret'].rolling(Config.VOLATILTY_PERIOD).std().fillna(0.01).values
    cost = Config.TRANSACTION_COST

    payoffs = np.zeros((len(df), 3), dtype=float)
    events = np.full((len(df), 3), Config.EVENT_HOLD, dtype=int)

    horizon = Config.PREDICTION_HORIZON
    valid_range = len(df) - horizon - 1

    for t in range(valid_range):
        entry = opens[t + 1]
        vol = max(volatility[t], 0.001)

        p_dist = Config.BARRIER_WIDTH * vol
        s_dist = Config.STOP_LOSS_WIDTH * vol

        p_highs = highs[t + 1: t + 1 + horizon]
        p_lows = lows[t + 1: t + 1 + horizon]
        final_p = closes[t + horizon]

        # 1. SHORT LOGIC
        tp_lvl, sl_lvl = entry * (1 - p_dist), entry * (1 + s_dist)
        hit_tp = _find_first_hit(p_lows, tp_lvl, 'below')
        hit_sl = _find_first_hit(p_highs, sl_lvl, 'above')

        if hit_tp < hit_sl:
            payoffs[t, 0] = (entry - tp_lvl) / entry - cost
            events[t, 0] = Config.EVENT_TP
        elif hit_sl < hit_tp:
            payoffs[t, 0] = (entry - sl_lvl) / entry - cost
            events[t, 0] = Config.EVENT_SL
        else:
            payoffs[t, 0] = (entry - final_p) / entry - cost
            events[t, 0] = Config.EVENT_DRIFT

        # 2. HOLD LOGIC
        payoffs[t, 1] = 0.0
        events[t, 1] = Config.EVENT_HOLD

        # 3. LONG LOGIC
        tp_lvl, sl_lvl = entry * (1 + p_dist), entry * (1 - s_dist)
        hit_tp = _find_first_hit(p_highs, tp_lvl, 'above')
        hit_sl = _find_first_hit(p_lows, sl_lvl, 'below')

        if hit_tp < hit_sl:
            payoffs[t, 2] = (tp_lvl - entry) / entry - cost
            events[t, 2] = Config.EVENT_TP
        elif hit_sl < hit_tp:
            payoffs[t, 2] = (sl_lvl - entry) / entry - cost
            events[t, 2] = Config.EVENT_SL
        else:
            payoffs[t, 2] = (final_p - entry) / entry - cost
            events[t, 2] = Config.EVENT_DRIFT

    return payoffs, events


def build_tensors(df, sector_id, ticker):
    """
    Calls _generate_payoffs & constructs tensors.
    """
    raw_payoffs, raw_events = _generate_payoffs(df)

    feat_cols = ['log_ret', 'vol_log_chg', 'price_shape', 'ETF_Ret',
                 'spy_log_ret', 'spy_shape', 'tnx_chg', 'vix_chg', 'dxy_ret', 'oil_ret',
                 'sin_dow', 'cos_dow', 'sin_month', 'cos_month']

    data_vals = df[feat_cols].values

    t_X, t_s, t_p, t_y = [], [], [], []
    t_events, t_adj_p = [], []
    t_meta = []

    start_t, end_t = Config.LOOKBACK_WINDOW, len(df) - Config.PREDICTION_HORIZON

    for t in range(start_t, end_t):
        # A. Feature Scaling (Z-Score)
        x_win = data_vals[t - Config.LOOKBACK_WINDOW: t].copy()

        means = np.nanmean(x_win[:, :10], axis=0)
        stds = np.nanstd(x_win[:, :10], axis=0) + 1e-6

        x_win[:, :10] = (x_win[:, :10] - means) / stds
        x_win = np.clip(x_win, -5.0, 5.0)

        t_X.append(x_win)
        t_s.append(sector_id)

        # B. Label Generation
        decision_idx = t - 1

        # get raw pay-off
        p_vec = raw_payoffs[decision_idx]
        e_vec = raw_events[decision_idx]

        # generate sample weights
        # 0 for long/short if -ve, min_profit for hold
        # y is arg max, we use max for sample weight in loss function
        adj_s = max(0.0, p_vec[0])
        adj_l = max(0.0, p_vec[2])
        adj_h = Config.MIN_PROFIT
        adj_vec = np.array([adj_s, adj_h, adj_l], dtype=float)
        label = np.argmax(adj_vec)

        t_p.append(p_vec)
        t_events.append(e_vec)
        t_adj_p.append(adj_vec)
        t_y.append(label)

        # store for inference
        t_meta.append({
            'Date': df.index[decision_idx],
            'Ticker': ticker,
            'Close': df['Close'].iloc[decision_idx]
        })

    return t_X, t_s, t_p, t_y, t_events, t_adj_p, t_meta


def process_data():

    #--- SET UP PATH ---
    if not os.path.exists(Config.PROCESSED_DIR):
        os.makedirs(Config.PROCESSED_DIR)

    # --- READ IN DATA ---
    macro_df = pd.read_pickle(os.path.join(Config.RAW_DIR, "macro_etf_data.pkl"))
    ticker_df = pd.read_pickle(os.path.join(Config.RAW_DIR, "tickers_data.pkl"))

    # helper
    def get_pct(target):
        if target in macro_df:
            return macro_df[target]['Close'].pct_change().fillna(0)
        return pd.Series(0, index=macro_df.index)

    # --- PREPARE FEATURES DIRECTLY PER SPLIT---

    # Initialize containers
    data = {
        'train': {'X': [], 's': [], 'p': [], 'y': [], 'events': [], 'adj_p': []},
        'val': {'X': [], 's': [], 'p': [], 'y': [], 'events': [], 'adj_p': []},
        'test': {'X': [], 's': [], 'p': [], 'y': [], 'events': [], 'adj_p': []}
    }
    meta_records = {'val': [], 'test': []}
    test_start_date = pd.Timestamp(Config.TEST_START_DATE)

    print(f"Processing: Separate Test (>= {test_start_date.date()}), then Split History (80/20).")

    # Calculate Macro features once
    spy = macro_df['SPY'].copy()
    spy['log_ret'] = np.log(spy['Close'] / spy['Close'].shift(1)).fillna(0)
    tnx = get_pct('^TNX')
    vix = get_pct('^VIX')
    dxy = get_pct('DX-Y.NYB')
    oil = get_pct('CL=F')

    # Iterate through each stock
    # calc & assemble features, them split
    for ticker in Config.TICKERS:
        if ticker not in ticker_df:
            continue

        # 1. Ticker Specific Data
        df = ticker_df[ticker].copy()
        df = df.sort_index()
        mask_valid = (df['Open'] > 0) & (df['Close'] > 0)
        df = df[mask_valid].copy()
        if len(df) < Config.LOOKBACK_WINDOW + Config.PREDICTION_HORIZON:
            continue

        # 2. TIcker specificFeatures
        df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1)).fillna(0)
        v_curr = df['Volume'].replace(0, 1)
        v_prev = df['Volume'].shift(1).replace(0, 1)
        df['vol_log_chg'] = np.log(v_curr / v_prev).fillna(0)

        roll_mean = df['Close'].rolling(20).mean()
        roll_std = df['Close'].rolling(20).std()
        df['price_shape'] = ((df['Close'] - roll_mean) / (roll_std + 1e-6)).fillna(0)

        df = df.join(spy['log_ret'].rename('spy_log_ret'), how='left')
        df['spy_shape'] = df['spy_log_ret'].rolling(20).mean().fillna(0)

        # add ETF and sector ID to ticker features
        sector_id = Config.SECTOR_MAP.get(ticker, 0)
        etf_sym = Config.ETF_MAP.get(ticker, 'SPY')
        if etf_sym in macro_df.columns.levels[0]:
            etf = macro_df[etf_sym].copy()
            etf = etf[etf['Close'] > 0]
            etf_ret = np.log(etf['Close'] / etf['Close'].shift(1)).fillna(0)
            df = df.join(etf_ret.rename('ETF_Ret'), how='left')
        else:
            df['ETF_Ret'] = 0.0

        # add macro to ticker features
        df = df.join(tnx.rename('tnx_chg'), how='left')
        df = df.join(vix.rename('vix_chg'), how='left')
        df = df.join(dxy.rename('dxy_ret'), how='left')
        df = df.join(oil.rename('oil_ret'), how='left')

        # add positional embedding
        df['sin_dow'] = np.sin(2 * np.pi * df.index.dayofweek / 5)
        df['cos_dow'] = np.cos(2 * np.pi * df.index.dayofweek / 5)
        df['sin_month'] = np.sin(2 * np.pi * df.index.month / 12)
        df['cos_month'] = np.cos(2 * np.pi * df.index.month / 12)

        df.fillna(0, inplace=True)

        # Build Tensors
        res = build_tensors(df, sector_id, ticker)
        t_X, t_s, t_p, t_y, t_events, t_adj_p, t_meta = res

        if len(t_X) == 0:
            continue

        # Split into train, validate & test
        # Identify where Test starts
        test_idx = len(t_X)
        for i, m in enumerate(t_meta):
            if m['Date'] >= test_start_date:
                test_idx = i
                break

        # Separate Test from rest
        history_X = t_X[:test_idx]
        history_s = t_s[:test_idx]
        history_p = t_p[:test_idx]
        history_y = t_y[:test_idx]
        history_events = t_events[:test_idx]
        history_adj_p = t_adj_p[:test_idx]
        history_meta = t_meta[:test_idx]

        test_slice_X = t_X[test_idx:]
        test_slice_s = t_s[test_idx:]
        test_slice_p = t_p[test_idx:]
        test_slice_y = t_y[test_idx:]
        test_slice_events = t_events[test_idx:]
        test_slice_adj_p = t_adj_p[test_idx:]
        test_slice_meta = t_meta[test_idx:]

        # Split rest (80/20) into Train/Val
        split_idx = int(len(history_X) * 0.8)

        # Append to Train
        data['train']['X'].extend(history_X[:split_idx])
        data['train']['s'].extend(history_s[:split_idx])
        data['train']['p'].extend(history_p[:split_idx])
        data['train']['y'].extend(history_y[:split_idx])
        data['train']['events'].extend(history_events[:split_idx])
        data['train']['adj_p'].extend(history_adj_p[:split_idx])

        # Append to Val
        data['val']['X'].extend(history_X[split_idx:])
        data['val']['s'].extend(history_s[split_idx:])
        data['val']['p'].extend(history_p[split_idx:])
        data['val']['y'].extend(history_y[split_idx:])
        data['val']['events'].extend(history_events[split_idx:])
        data['val']['adj_p'].extend(history_adj_p[split_idx:])
        meta_records['val'].extend(history_meta[split_idx:])

        # Append to Test
        if len(test_slice_X) > 0:
            data['test']['X'].extend(test_slice_X)
            data['test']['s'].extend(test_slice_s)
            data['test']['p'].extend(test_slice_p)
            data['test']['y'].extend(test_slice_y)
            data['test']['events'].extend(test_slice_events)
            data['test']['adj_p'].extend(test_slice_adj_p)
            meta_records['test'].extend(test_slice_meta)

    # --- SAVE TENSORS---

    print(f"Saving Tensors to {Config.PROCESSED_DIR}...")

    for split in ['train', 'val', 'test']:
        if len(data[split]['X']) == 0:
            print(f"WARNING: No data generated for {split} split!")
            continue

        print(f"  > Saving {split.upper()} ({len(data[split]['X'])} samples)...")

        np.save(os.path.join(Config.PROCESSED_DIR, f"{split}_X.npy"),
                np.array(data[split]['X'], dtype=np.float32).transpose(0, 2, 1))
        np.save(os.path.join(Config.PROCESSED_DIR, f"{split}_sector.npy"),
                np.array(data[split]['s'], dtype=np.int64))
        np.save(os.path.join(Config.PROCESSED_DIR, f"{split}_payoffs.npy"),
                np.array(data[split]['p'], dtype=np.float32))
        np.save(os.path.join(Config.PROCESSED_DIR, f"{split}_y.npy"),
                np.array(data[split]['y'], dtype=np.int64))
        np.save(os.path.join(Config.PROCESSED_DIR, f"{split}_events.npy"),
                np.array(data[split]['events'], dtype=np.int64))
        np.save(os.path.join(Config.PROCESSED_DIR, f"{split}_adj_payoffs.npy"),
                np.array(data[split]['adj_p'], dtype=np.float32))

        if split in ['val', 'test'] and len(meta_records[split]) > 0:
            pd.DataFrame(meta_records[split]).sort_values(['Date', 'Ticker']).to_csv(
                os.path.join(Config.PROCESSED_DIR, f"{split}_tape.csv"), index=False
            )

    print("Done.")

if __name__ == "__main__":
    process_data()