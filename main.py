# 引入所需库
from pytdx.hq import TdxHq_API
import pandas as pd
import threading
import os
import time
import shelve
from concurrent.futures import ThreadPoolExecutor, as_completed

from sklearn.preprocessing import MinMaxScaler
import numpy as np

from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

log_buffer = []
log_lock = threading.Lock()

def log(msg):
    with log_lock:
        log_buffer.append(msg)
        if len(log_buffer) > 100:
            log_buffer.pop(0)

def get_log():
    with log_lock:
        return '\n'.join(log_buffer)

def fetch_stock_data(api, stock_code, start_date_int, count):
    """
    从通达信获取指定股票的历史日线数据。
    stock_code: 股票代码，如 '600519'
    start_date_int: 数据在通达信服务器上的起始位置索引
    count: 获取的数据条数
    支持5次重试，每次失败sleep 1秒
    """
    # 2 for BJ, 1 for SH, 0 for SZ
    if stock_code.startswith('6'):
        market_code = 1
    elif stock_code.startswith('8'):
        market_code = 2
    else:
        market_code = 0
    df = None
    for attempt in range(5):
        try:
            data = api.get_security_bars(9, market_code, stock_code, start_date_int, count)
            if data:
                df = pd.DataFrame(data)
                if len(df) >= 30:
                    df['trade_date'] = pd.to_datetime(df['datetime']).dt.date
                    df = df[['trade_date', 'open', 'high', 'low', 'close', 'amount']]
                    break
        except Exception as e:
            print(f"获取股票 {stock_code} 数据时出错(第{attempt+1}次): {e}")
        if attempt < 4:
            print(f"重试获取股票 {stock_code} 数据...")
            time.sleep(1)
    return df

def normalize_window(data_window):
    """
    对一个30日的数据窗口（包含OHLC和amount）进行Min-Max归一化。
    """
    # 确保输入是numpy数组
    data = np.array(data_window)
    # 创建归一化处理器 [[29]]
    scaler = MinMaxScaler()
    # 对数据进行拟合并转换
    normalized_data = scaler.fit_transform(data)
    return normalized_data

def calculate_dtw_distance(series1, series2):
    """
    计算两个时间序列的DTW距离。
    """
    # # 使用fastdtw计算距离，euclidean是默认的距离度量 [[129]][[132]]
    # # 确保输入为1-D 向量
    # s1 = np.ravel(series1)
    # s2 = np.ravel(series2)
    distance, path = fastdtw(series1, series2, dist=2)
    return distance

def calculate_similarity(target_window, history_window):
    """
    计算目标窗口和历史窗口之间的K线形态与成交额综合相似度。
    """
    # 1. 数据归一化
    # target_window和history_window应为(30, 5)的numpy数组，列顺序为O,H,L,C,amount
    norm_target = normalize_window(target_window)
    norm_history = normalize_window(history_window)
    
    # 2. 提取K线和成交额数据
    # K线数据 (OHLC)
    target_kline = norm_target[:, :4]
    history_kline = norm_history[:, :4]
    
    # 成交额数据
    target_volume = norm_target[:, 4]
    history_volume = norm_history[:, 4]
    
    # 3. 分别计算DTW距离
    # 对于多维的K线数据，可以计算每个维度(O,H,L,C)的DTW距离后求平均，
    # 作为一个简化的多维DTW评估 [[138]] 提及了多维欧氏距离)
    kline_distances = []
    for i in range(target_kline.shape[1]): # 遍历O,H,L,C
        dist = calculate_dtw_distance(target_kline[:, i], history_kline[:, i])
        kline_distances.append(dist)
    avg_kline_dist = np.mean(kline_distances)
    
    # 计算成交额的DTW距离
    volume_dist = calculate_dtw_distance(target_volume, history_volume)
    
    return avg_kline_dist, volume_dist

def screen_similar_stocks(target_stock_code, all_stock_codes, w_kline=0.5, w_volume=0.5, top_n=10):
    """
    主筛选函数。
    target_stock_code: 目标股票代码
    all_stock_codes: 全市场股票代码列表
    w_kline, w_volume: K线和成交额的权重 [[213]]
    top_n: 返回前N名
    """
    # 建立API连接
    api = TdxHq_API()
    if not api.connect('tdx.xmzq.com.cn', 7709):
        log("通达信服务器连接失败！")
        return []

    # 1. 获取目标模式
    # 获取最近约40个交易日数据以确保有30天数据
    target_df = fetch_stock_data(api, target_stock_code, 0, 40)
    if target_df is None or len(target_df) < 30:
        log(f"无法获取足够的目标股票 {target_stock_code} 数据。 数据内容: {target_df}")
        api.disconnect()
        return []
    target_window_data = target_df.tail(30)[['open', 'high', 'low', 'close', 'amount']].values
    
    results = []
    
    # 2. 遍历全市场股票进行匹配
    for idx, stock_code in enumerate(all_stock_codes):
        if stock_code == target_stock_code:
            continue
        log(f"[{idx+1}/{len(all_stock_codes)}] 正在分析股票: {stock_code}...")
        
        # 获取最近1年的数据（约250个交易日 + 30天窗口）
        history_df = fetch_stock_data_with_cache(api, stock_code, 0, 280)
        if history_df is None or len(history_df) < 60: # 需要至少一个完整的30天窗口
            log(f"股票{stock_code}数据不足，跳过。")
            continue
        
        history_data_full = history_df[['open', 'high', 'low', 'close', 'amount']].values
        best_similarity_for_stock = 0
        
        # 3. 使用30天滑动窗口进行匹配
        num_windows = len(history_data_full) - 30 + 1
        for i in range(num_windows):
            history_window_data = history_data_full[i : i + 30]
            
            # 计算K线和成交额的DTW距离
            kline_dist, volume_dist = calculate_similarity(target_window_data, history_window_data)
            
            # 4. 距离转换为相似度并计算综合分
            sim_kline = 1 / (1 + kline_dist)
            sim_volume = 1 / (1 + volume_dist)
            final_score = w_kline * sim_kline + w_volume * sim_volume
            
            # 更新该股票的最佳匹配分数
            if final_score > best_similarity_for_stock:
                best_similarity_for_stock = final_score
        
        if best_similarity_for_stock > 0:
            results.append({'code': stock_code, 'similarity': best_similarity_for_stock})
        log(f"股票{stock_code}分析完成，最佳相似度: {best_similarity_for_stock:.4f}")
    # 5. 排序并返回Top N
    results.sort(key=lambda x: x['similarity'], reverse=True)
    api.disconnect()
    
    return results[:top_n]

CACHE_DIR = os.path.join(os.path.dirname(__file__), "stock_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_PATH = os.path.join(CACHE_DIR, "stock_data_cache.db")  # 强制加.db后缀

def get_cached_stock_data(stock_code, count):
    # 缓存key增加当前日期
    today = pd.Timestamp.now().strftime("%Y%m%d")
    key = f"{stock_code}_{count}_{today}"
    with shelve.open(CACHE_PATH) as db:
        if key in db:
            return db[key]
    return None

def set_cached_stock_data(stock_code, count, df):
    # 缓存key增加当前日期
    today = pd.Timestamp.now().strftime("%Y%m%d")
    key = f"{stock_code}_{count}_{today}"
    with shelve.open(CACHE_PATH) as db:
        db[key] = df

def fetch_stock_data_with_cache(api, stock_code, start_date_int, count):
    cached = get_cached_stock_data(stock_code, count)
    if cached is not None:
        print(f"使用缓存数据: {stock_code}")
        return cached
    df = fetch_stock_data(api, stock_code, start_date_int, count)
    if df is not None and len(df) >= 30:
        set_cached_stock_data(stock_code, count, df)
    return df

# 新增：两两窗口相似度缓存
SIM_CACHE_DIR = os.path.join(os.path.dirname(__file__), "sim_cache")
os.makedirs(SIM_CACHE_DIR, exist_ok=True)
SIM_CACHE_PATH = os.path.join(SIM_CACHE_DIR, "sim_cache.db")  # 强制加.db后缀，避免dbm自动类型推断失败

def get_similarity_cache(target_code, stock_code, target_idx, history_idx, today):
    key = f"{target_code}_{stock_code}_{target_idx}_{history_idx}_{today}"
    with shelve.open(SIM_CACHE_PATH) as db:
        if key in db:
            return db[key]
    return None

def set_similarity_cache(target_code, stock_code, target_idx, history_idx, today, value):
    key = f"{target_code}_{stock_code}_{target_idx}_{history_idx}_{today}"
    with shelve.open(SIM_CACHE_PATH) as db:
        db[key] = value

# --- 示例调用 ---
if __name__ == '__main__':
    import gradio as gr
    import re

    def run_and_yield(target_stock_code, all_stock_codes_str, w_kline, w_volume, top_n, max_workers):
        global log_buffer
        with log_lock:
            log_buffer = []
        # 支持逗号或换行分隔
        all_stock_codes = [code.strip() for code in re.split(r'[,\n]', all_stock_codes_str) if code.strip()]
        yield get_log(), ""
        api = TdxHq_API()
        if not api.connect('tdx.xmzq.com.cn', 7709):
            log("通达信服务器连接失败！")
            yield get_log(), ""
            return
        # 目标股票数据缓存
        target_df = fetch_stock_data_with_cache(api, target_stock_code, 0, 40)
        if target_df is None or len(target_df) < 30:
            log(f"无法获取足够的目标股票 {target_stock_code} 数据。 数据内容: {target_df}")
            api.disconnect()
            yield get_log(), ""
            return
        target_window_data = target_df.tail(30)[['open', 'high', 'low', 'close', 'amount']].values
        results = []
        log(f"开始并行分析 {len(all_stock_codes)} 只股票...")
        yield get_log(), ""
        today = pd.Timestamp.now().strftime("%Y%m%d")
        # 并行处理
        def process_stock(stock_code, idx):
            if stock_code == target_stock_code:
                return None
            local_logs = []
            local_logs.append(f"[{idx+1}/{len(all_stock_codes)}] 正在分析股票: {stock_code}...")
            history_df = fetch_stock_data_with_cache(api, stock_code, 0, 280)
            if history_df is None or len(history_df) < 60:
                local_logs.append(f"股票{stock_code}数据不足，跳过。 ")
                return (local_logs, None)
            history_data_full = history_df[['open', 'high', 'low', 'close', 'amount']].values
            best_similarity_for_stock = 0
            num_windows = len(history_data_full) - 30 + 1
            for i in range(num_windows):
                # 缓存key: target_code, stock_code, 0, i, today
                sim_cache = get_similarity_cache(target_stock_code, stock_code, 0, i, today)
                if sim_cache is not None:
                    kline_dist, volume_dist = sim_cache
                else:
                    history_window_data = history_data_full[i : i + 30]
                    kline_dist, volume_dist = calculate_similarity(target_window_data, history_window_data)
                    set_similarity_cache(target_stock_code, stock_code, 0, i, today, (kline_dist, volume_dist))
                sim_kline = 1 / (1 + kline_dist)
                sim_volume = 1 / (1 + volume_dist)
                final_score = w_kline * sim_kline + w_volume * sim_volume
                if final_score > best_similarity_for_stock:
                    best_similarity_for_stock = final_score
            if best_similarity_for_stock > 0:
                local_logs.append(f"股票{stock_code}分析完成，最佳相似度: {best_similarity_for_stock:.4f}")
                return (local_logs, {'code': stock_code, 'similarity': best_similarity_for_stock})
            else:
                local_logs.append(f"股票{stock_code}分析完成，无有效相似度。")
                return (local_logs, None)

        # 控制线程数，防止过多连接
        try:
            max_workers = int(max_workers)
        except Exception:
            max_workers = 1
        max_workers = max(1, min(max_workers, len(all_stock_codes)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_stock, code, idx): (code, idx) 
                       for idx, code in enumerate(all_stock_codes) if code != target_stock_code}
            completed = 0
            for future in as_completed(futures):
                local_logs, result = future.result()
                # 串行写日志
                for msg in local_logs:
                    log(msg)
                if result:
                    results.append(result)
                completed += 1
                yield get_log(), ""
        results.sort(key=lambda x: x['similarity'], reverse=True)
        api.disconnect()
        if not results:
            result_str = "未找到相似股票或数据不足。"
        else:
            result_str = "排名 | 股票代码 | 综合相似度\n---|---|---\n"
            for i, stock in enumerate(results[:int(top_n)]):
                result_str += f"{i+1} | {stock['code']} | {stock['similarity']:.4f}\n"
        yield get_log(), result_str

    with gr.Blocks() as demo:
        gr.Markdown("""
        # 股票K线形态与成交额相似度筛选
        输入股票代码集合（用英文逗号或换行分隔），目标股票代码，以及参数，筛选最相似的股票。
        """)
        with gr.Row():
            all_stock_codes_in = gr.Textbox(label="股票代码集合 (逗号或换行分隔)", value="600036,000001,601318,000725,600519,002415")
            target_stock_in = gr.Textbox(label="目标股票代码", value="600519")
        with gr.Row():
            w_kline_in = gr.Slider(0, 1, value=0.7, step=0.05, label="K线形态权重")
            w_volume_in = gr.Slider(0, 1, value=0.3, step=0.05, label="成交额权重")
            top_n_in = gr.Number(value=10, precision=0, label="返回Top N")
            max_workers_in = gr.Number(value=2, precision=0, label="最大并行线程数", info="建议1-8，过大可能被服务器限流")
        run_btn = gr.Button("开始筛选")
        with gr.Row():
            log_out = gr.Textbox(label="日志输出 (实时)", lines=10, interactive=False)
            result_out = gr.Textbox(label="筛选结果", lines=12)
        run_btn.click(
            run_and_yield,
            inputs=[target_stock_in, all_stock_codes_in, w_kline_in, w_volume_in, top_n_in, max_workers_in],
            outputs=[log_out, result_out],
            api_name="run_and_yield",
            show_progress=True
        )

    demo.launch()
