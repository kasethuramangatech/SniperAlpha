import torch
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pandas.plotting import table
import config as Config
from model_core import AlphaStrategist

MODEL_INDICES = list(range(len(Config.ENSEMBLE_SEEDS)))
THRESHOLDS_TO_RUN = Config.THRESHOLDS_TO_RUN
SPLITS_TO_RUN = ['val', 'test']

SECTOR_NAMES = {
    0: "Tech/Growth", 1: "Financials", 2: "Healthcare",
    3: "Cons. Staples", 4: "Ind/Energy"
}

OUTPUT_DIR = Config.REPORTS_DIR
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


# ==========================================
# 1. DATA LOADING
# ==========================================
def load_resources(split='val'):
    """
    Loads data for a specific split (val or test).
    Handles legacy naming for validation tape.
    """
    print(f"\n=== Loading Data Resources [{split.upper()}] ===")

    # 1. Load Tensors
    try:
        X = np.load(os.path.join(Config.PROCESSED_DIR, f"{split}_X.npy"))
        s = np.load(os.path.join(Config.PROCESSED_DIR, f"{split}_sector.npy"))
        y = np.load(os.path.join(Config.PROCESSED_DIR, f"{split}_y.npy"))
        payoffs = np.load(os.path.join(Config.PROCESSED_DIR, f"{split}_payoffs.npy"))
        events = np.load(os.path.join(Config.PROCESSED_DIR, f"{split}_events.npy"))

        t_X = torch.from_numpy(X).float()
        t_s = torch.from_numpy(s).long()

    except FileNotFoundError:
        print(f"Skipping {split}: Tensor files not found (e.g., {split}_X.npy missing).")
        return None

    # 2. Load Tape (Metadata)
    # Handle legacy naming: 'validation_tape.csv' vs generic '{split}_tape.csv'
    if split == 'val':
        tape_path = os.path.join(Config.PROCESSED_DIR, "validation_tape.csv")
    else:
        tape_path = os.path.join(Config.PROCESSED_DIR, f"{split}_tape.csv")

    if os.path.exists(tape_path):
        tape_df = pd.read_csv(tape_path)
        tape_df['Date'] = pd.to_datetime(tape_df['Date'])
    else:
        print(f"CRITICAL: Tape file not found at {tape_path}!")
        return None

    # 3. Load SPY for Benchmarking (Shared Resource)
    macro_path = os.path.join(Config.RAW_DIR, "macro_etf_data.pkl")
    spy_series = None
    if os.path.exists(macro_path):
        try:
            macro_df = pd.read_pickle(macro_path)
            # Handle MultiIndex extraction
            target = None
            if 'SPY' in macro_df.columns:
                target = macro_df['SPY']
            elif 'SPY' in macro_df.columns.levels[0]:
                target = macro_df['SPY']

            if target is not None:
                spy_series = target['Close'].pct_change(fill_method=None).fillna(0)
        except Exception as e:
            print(f"Warning: Could not load SPY benchmark data. {e}")

    return (t_X, t_s), y, payoffs, events, tape_df, spy_series


def load_models():
    models = []
    for idx in MODEL_INDICES:
        p = os.path.join(Config.MODEL_PATH, f"model_{idx}.pth")
        if os.path.exists(p):
            try:
                m = AlphaStrategist().to(Config.DEVICE)
                c = torch.load(p, map_location=Config.DEVICE)
                sd = {k.replace("_orig_mod.", ""): v for k, v in c['model_state_dict'].items()}
                m.load_state_dict(sd)
                m.eval()
                models.append(m)
                print(f"Loaded Model {idx}")
            except Exception as e:
                print(f"Failed to load Model {idx}: {e}")
        else:
            print(f"Model {idx} not found at {p}")
    return models


# ==========================================
# 2. INFERENCE ENGINE
# ==========================================
def run_inference(X, s, models):
    dataset = torch.utils.data.TensorDataset(X, s)
    loader = torch.utils.data.DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    all_probs = []

    print("Running Inference...", end=" ")
    with torch.no_grad():
        for bx, bs in loader:
            bx, bs = bx.to(Config.DEVICE), bs.to(Config.DEVICE)
            probs = torch.stack([torch.softmax(m(bx, bs), dim=1) for m in models]).mean(dim=0)
            all_probs.append(probs.cpu().numpy())
    print("Done.")
    return np.concatenate(all_probs)


def build_master_df(probs, y_true, sectors, payoffs, events, tape_df):
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)

    df = tape_df.copy()
    # Align lengths just in case
    df = df.iloc[:len(preds)].reset_index(drop=True)

    df['Sector_ID'] = sectors
    df['Sector'] = df['Sector_ID'].map(SECTOR_NAMES)
    df['True_Label'] = y_true
    df['Pred_Label'] = preds
    df['Confidence'] = confs

    # Payoff Logic
    df['Realized_PnL'] = payoffs[np.arange(len(payoffs)), preds]
    df['Potential_PnL'] = payoffs[np.arange(len(payoffs)), y_true]
    df['Pred_Event'] = events[np.arange(len(events)), preds]

    return df


# ==========================================
# 3. METRICS & PLOTTING
# ==========================================
def calculate_risk_metrics(daily_returns, benchmark_returns=None):
    if len(daily_returns) < 2:
        return {k: 0.0 for k in ['Sharpe', 'Sortino', 'MDD', 'CAGR', 'Corr']}

    mean_ret = daily_returns.mean()
    std_ret = daily_returns.std()
    ann_factor = 252

    sharpe = np.sqrt(ann_factor) * (mean_ret / std_ret) if std_ret > 1e-9 else 0.0

    neg_rets = daily_returns[daily_returns < 0]
    std_neg = neg_rets.std()
    sortino = np.sqrt(ann_factor) * (mean_ret / std_neg) if std_neg > 1e-9 else 0.0

    cum_ret = (1 + daily_returns).cumprod()
    peak = cum_ret.cummax()
    drawdown = (cum_ret - peak) / peak
    mdd = drawdown.min()

    total_days = (daily_returns.index[-1] - daily_returns.index[0]).days
    if total_days > 0:
        total_ret = cum_ret.iloc[-1]
        cagr = (total_ret ** (365.0 / total_days)) - 1
    else:
        cagr = 0.0

    corr = 0.0
    if benchmark_returns is not None:
        aligned = pd.concat([daily_returns, benchmark_returns], axis=1, join='inner')
        if len(aligned) > 10:
            corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])

    return {'Sharpe': sharpe, 'Sortino': sortino, 'MDD': mdd, 'CAGR': cagr, 'Corr': corr}


def calculate_trade_metrics(executed_trades_df):
    if len(executed_trades_df) == 0:
        return 0.0, 0.0, 0.0

    wins = (executed_trades_df['Realized_PnL'] > 0).sum()
    total = len(executed_trades_df)
    acc_count = wins / total

    gross_win = executed_trades_df.loc[executed_trades_df['Realized_PnL'] > 0, 'Realized_PnL'].sum()
    gross_loss = abs(executed_trades_df.loc[executed_trades_df['Realized_PnL'] < 0, 'Realized_PnL'].sum())
    total_abs = gross_win + gross_loss
    acc_val = gross_win / total_abs if total_abs > 1e-9 else 0.0

    avg_net = executed_trades_df['Realized_PnL'].mean()

    return acc_count, acc_val, avg_net


# ==========================================
# 4. REALISTIC PORTFOLIO BACKTESTER
# ==========================================
def generate_realistic_equity(df, spy_series, threshold, split_name):
    """
    Simulates Portfolio, saving output with split_name prefix.
    """
    print(f"Generating REALISTIC Portfolio Sim ({split_name}) > {threshold:.0%}")

    INITIAL_CAPITAL = 100_000
    MAX_SLOTS = 10
    POS_SIZE_PCT = 0.10

    df = df.sort_values('Date')
    dates = sorted(df['Date'].unique())

    cash = INITIAL_CAPITAL
    equity_curve = []
    executed_trades = []
    active_slots = []  # list of expiry dates

    for d in dates:
        # Release Slots
        active_slots = [expiry for expiry in active_slots if expiry > d]

        # Identify Candidates
        candidates = df[
            (df['Date'] == d) &
            (df['Confidence'] >= threshold) &
            (df['Pred_Label'] != 1)
            ].copy()

        # Sort by Confidence
        candidates = candidates.sort_values('Confidence', ascending=False)

        for _, row in candidates.iterrows():
            if len(active_slots) >= MAX_SLOTS:
                break

            bet_size = INITIAL_CAPITAL * POS_SIZE_PCT
            pnl = bet_size * row['Realized_PnL']
            cash += pnl
            executed_trades.append(row)

            # Occupy Slot for 5 days
            expiry_date = d + pd.Timedelta(days=5)
            active_slots.append(expiry_date)

        equity_curve.append({'Date': d, 'Equity': cash, 'Slots_Used': len(active_slots)})

    eq_df = pd.DataFrame(equity_curve).set_index('Date')
    exec_df = pd.DataFrame(executed_trades)

    # --- METRICS ---
    daily_ret = eq_df['Equity'].pct_change(fill_method=None).fillna(0)

    if spy_series is not None:
        spy_aligned = spy_series.reindex(eq_df.index).fillna(0)
        spy_eq = (1 + spy_aligned).cumprod()
        spy_eq = spy_eq / spy_eq.iloc[0] * INITIAL_CAPITAL
        m_stats = calculate_risk_metrics(daily_ret, spy_aligned)
        s_stats = calculate_risk_metrics(spy_aligned, None)
    else:
        spy_eq = pd.Series(INITIAL_CAPITAL, index=eq_df.index)
        m_stats = calculate_risk_metrics(daily_ret, None)
        s_stats = {k: 0.0 for k in m_stats}

    acc_count, acc_val, avg_net = calculate_trade_metrics(exec_df)

    # --- PLOTTING ---
    fig = plt.figure(figsize=(20, 8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1])

    ax0 = plt.subplot(gs[0])
    ax0.plot(eq_df.index, eq_df['Equity'], label=f'Model (Top {MAX_SLOTS})', color='#2ecc71', linewidth=2)
    ax0.plot(spy_eq.index, spy_eq, label='SPY Benchmark', color='#95a5a6', linewidth=1.5, alpha=0.8)
    ax0.set_title(f"[{split_name.upper()}] Realistic Equity ($100k, Max {MAX_SLOTS} Pos)", fontsize=14, weight='bold')
    ax0.set_ylabel("Account Value ($)")
    ax0.legend(loc='upper left')
    ax0.grid(True, alpha=0.3)

    ax1 = plt.subplot(gs[1])
    ax1.axis('off')

    data_list = [
        ['CAGR', f"{m_stats['CAGR']:+.2%}", f"{s_stats['CAGR']:+.2%}"],
        ['Sharpe', f"{m_stats['Sharpe']:.2f}", f"{s_stats['Sharpe']:.2f}"],
        ['Sortino', f"{m_stats['Sortino']:.2f}", f"{s_stats['Sortino']:.2f}"],
        ['Max DD', f"{m_stats['MDD']:+.2%}", f"{s_stats['MDD']:+.2%}"],
        ['Correlation', f"{m_stats['Corr']:.2f}", "-"],
        ['---', '---', '---'],
        ['Acc (Count)', f"{acc_count:.1%}", "-"],
        ['Acc (Value)', f"{acc_val:.1%}", "-"],
        ['Avg Net/Trade', f"{avg_net:+.2%}", "-"],
        ['Avg Slots', f"{eq_df['Slots_Used'].mean():.1f}", "-"]
    ]
    cols = ['Metric', 'Model', 'SPY']
    df_metrics = pd.DataFrame(data_list, columns=cols)

    tbl = table(ax1, df_metrics, loc='center', cellLoc='center')
    tbl.scale(1.2, 2.0)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#34495e');
            cell.set_text_props(color='white', weight='bold')
        elif col == 0:
            cell.set_facecolor('#ecf0f1');
            cell.set_text_props(weight='bold')

    plt.tight_layout()
    # SAVE WITH SPLIT NAME
    out_name = f"{split_name}_realistic_equity_conf_{int(threshold * 100)}.png"
    plt.savefig(os.path.join(OUTPUT_DIR, out_name), dpi=300)
    plt.close()
    print(f"Saved -> {out_name}")

    summary = {
        'Confidence': f"{threshold:.0%}",
        'CAGR': m_stats['CAGR'],
        'Sharpe': m_stats['Sharpe'],
        'Sortino': m_stats['Sortino'],
        'MDD': m_stats['MDD'],
        'Corr_SPY': m_stats['Corr'],
        'Acc_Count': acc_count,
        'Acc_Value': acc_val,
        'Avg_Net': avg_net,
        'Slots_Used': eq_df['Slots_Used'].mean()
    }
    return summary


def generate_report(df, threshold, split_name):
    """
    Generates Diagnostic Table with split_name prefix.
    """
    print(f"Generating Diagnostic Report ({split_name}) > {threshold:.0%}")
    oracle_df = df[df['True_Label'] != 1].copy()

    def get_oracle_baseline(sector, direction):
        mask = pd.Series(True, index=oracle_df.index)
        if sector != 'ALL': mask &= (oracle_df['Sector'] == sector)
        if direction == 'LONG':
            mask &= (oracle_df['True_Label'] == 2)
        elif direction == 'SHORT':
            mask &= (oracle_df['True_Label'] == 0)
        subset = oracle_df[mask]
        return len(subset), subset['Potential_PnL'].sum()

    def calculate_row_stats(subset_df, oracle_sum_pnl, oracle_count):
        actions = subset_df[subset_df['Pred_Label'] != 1].copy()
        model_count = len(actions)
        model_return = actions['Realized_PnL'].sum()

        if model_count > 0:
            tp_pct = (actions['Pred_Event'] == Config.EVENT_TP).mean()
            sl_pct = (actions['Pred_Event'] == Config.EVENT_SL).mean()

            gross_win = actions.loc[actions['Realized_PnL'] > 0, 'Realized_PnL'].sum()
            gross_loss = abs(actions.loc[actions['Realized_PnL'] < 0, 'Realized_PnL'].sum())
            wr_count = (actions['Realized_PnL'] > 0).mean()
            wr_return = gross_win / (gross_win + gross_loss) if (gross_win + gross_loss) > 0 else 0.0
            avg_net_ret = actions['Realized_PnL'].mean()
        else:
            tp_pct, sl_pct = 0, 0
            wr_count, wr_return = 0, 0
            avg_net_ret = 0

        return {
            'Opp_Count': oracle_count, 'Opp_Ret': oracle_sum_pnl,
            'Mod_Count': model_count, 'Mod_Ret': model_return,
            'TP%': tp_pct, 'SL%': sl_pct,
            'WR_Cnt': wr_count, 'WR_Ret': wr_return,
            'Avg_Net': avg_net_ret
        }

    active_df = df.copy()
    low_conf = active_df['Confidence'] < threshold
    active_df.loc[low_conf, 'Pred_Label'] = 1
    active_df.loc[low_conf, 'Realized_PnL'] = 0.0
    active_df.loc[low_conf, 'Pred_Event'] = Config.EVENT_HOLD

    results = []
    sectors = sorted([x for x in df['Sector'].unique() if pd.notna(x)])

    for sec in sectors:
        # Longs
        o_cnt, o_ret = get_oracle_baseline(sec, 'LONG')
        sub = active_df[(active_df['Sector'] == sec) & (active_df['Pred_Label'] == 2)]
        stats = calculate_row_stats(sub, o_ret, o_cnt)
        stats['Sector'] = f"{sec} (Long)"
        results.append(stats)
        # Shorts
        o_cnt, o_ret = get_oracle_baseline(sec, 'SHORT')
        sub = active_df[(active_df['Sector'] == sec) & (active_df['Pred_Label'] == 0)]
        stats = calculate_row_stats(sub, o_ret, o_cnt)
        stats['Sector'] = f"{sec} (Short)"
        results.append(stats)

    # Total
    o_cnt, o_ret = get_oracle_baseline('ALL', 'TOTAL')
    sub = active_df[active_df['Pred_Label'] != 1]
    stats = calculate_row_stats(sub, o_ret, o_cnt)
    stats['Sector'] = "GRAND TOTAL"
    results.append(stats)

    res_df = pd.DataFrame(results)

    # Formatting & Plotting
    disp = res_df.copy()
    for c in ['Opp_Count', 'Mod_Count']: disp[c] = disp[c].map('{:,.0f}'.format)
    for c in ['TP%', 'SL%', 'WR_Cnt', 'WR_Ret']: disp[c] = disp[c].map('{:.1%}'.format)
    for c in ['Opp_Ret', 'Mod_Ret']: disp[c] = disp[c].map('{:+.2f}'.format)
    disp['Avg_Net'] = disp['Avg_Net'].map('{:+.2%}'.format)

    col_map = {
        'Sector': 'Sector', 'Opp_Count': 'Opp #', 'Opp_Ret': 'Opp ΣR',
        'Mod_Count': 'Mod #', 'Mod_Ret': 'Mod ΣR', 'TP%': 'TP%', 'SL%': 'SL%',
        'WR_Cnt': 'Win(Cnt)', 'WR_Ret': 'Win($)', 'Avg_Net': 'Avg Net'
    }
    disp = disp[list(col_map.keys())].rename(columns=col_map)

    fig, ax = plt.subplots(figsize=(20, len(res_df) * 0.5 + 3))
    ax.axis('off')
    tbl = table(ax, disp, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False);
    tbl.set_fontsize(9);
    tbl.scale(1.0, 1.8)

    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#2c3e50');
            cell.set_text_props(color='white', weight='bold')
        elif row > 0:
            sec_name = disp.iloc[row - 1]['Sector']
            if "(Long)" in sec_name:
                cell.set_facecolor('#e8f8f5')
            elif "(Short)" in sec_name:
                cell.set_facecolor('#fdedec')
            elif "TOTAL" in sec_name:
                cell.set_facecolor('#d6dbdf'); cell.set_text_props(weight='bold')

    plt.title(f"[{split_name.upper()}] Diagnostic Report (Confidence > {threshold:.0%})", fontsize=18, weight='bold')

    # SAVE WITH SPLIT NAME
    out_name = f"{split_name}_report_conf_{int(threshold * 100)}.png"
    plt.savefig(os.path.join(OUTPUT_DIR, out_name), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved -> {out_name}")


def save_summary_comparison(stats_list, split_name):
    """
    Saves consolidated table with split_name prefix.
    """
    print(f"\n=== Generating Confidence Comparison ({split_name}) ===")
    df = pd.DataFrame(stats_list)
    cols = ['Confidence', 'CAGR', 'Sharpe', 'Sortino', 'MDD', 'Corr_SPY',
            'Acc_Count', 'Acc_Value', 'Avg_Net', 'Slots_Used']
    df = df[cols]

    csv_name = f"{split_name}_confidence_comparison.csv"
    df.to_csv(os.path.join(OUTPUT_DIR, csv_name), index=False)

    fig, ax = plt.subplots(figsize=(12, len(df) * 0.8 + 2))
    ax.axis('off')

    disp = df.copy()
    for c in ['CAGR', 'MDD', 'Acc_Count', 'Acc_Value', 'Avg_Net']:
        disp[c] = disp[c].map('{:+.2%}'.format)
    for c in ['Sharpe', 'Sortino', 'Corr_SPY', 'Slots_Used']:
        disp[c] = disp[c].map('{:.2f}'.format)

    tbl = table(ax, disp, loc='center', cellLoc='center')
    tbl.scale(1.2, 2.0)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#8e44ad');
            cell.set_text_props(color='white', weight='bold')

    plt.title(f"[{split_name.upper()}] Model Performance vs Confidence", fontsize=16, weight='bold')

    img_name = f"{split_name}_confidence_comparison.png"
    plt.savefig(os.path.join(OUTPUT_DIR, img_name), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved -> {img_name} & {csv_name}")


if __name__ == "__main__":
    models = load_models()

    if models:
        for split in SPLITS_TO_RUN:
            data_pack = load_resources(split=split)

            if data_pack:
                (t_X, t_s), val_y, val_payoffs, val_events, tape_df, spy_series = data_pack

                print(f"=== Running Inference on {split.upper()} ===")
                probs = run_inference(t_X, t_s, models)
                master_df = build_master_df(probs, val_y, t_s.numpy(), val_payoffs, val_events, tape_df)

                summary_stats = []
                for t in THRESHOLDS_TO_RUN:
                    # 1. Run Equity Sim & Get Stats (PASS SPLIT NAME)
                    stats = generate_realistic_equity(master_df, spy_series, t, split)
                    summary_stats.append(stats)

                    # 2. Generate Sector Report (PASS SPLIT NAME)
                    generate_report(master_df, t, split)

                # 3. Save Master Comparison (PASS SPLIT NAME)
                save_summary_comparison(summary_stats, split)

            else:
                print(f"Skipping split: {split}")

        print("\nAll tasks done.")