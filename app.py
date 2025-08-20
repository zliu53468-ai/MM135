from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
from datetime import datetime, timedelta
import random
import os
import joblib # 用於儲存和載入模型
from sklearn.ensemble import RandomForestClassifier # 引入隨機森林分類器
from sklearn.preprocessing import LabelEncoder # 用於處理類別標籤

app = Flask(__name__)
CORS(app)

# 用於儲存訓練好的 ML 模型和其標籤編碼器的全域變數
ml_model = None
ml_label_encoder = None
MODEL_FILE = 'baccarat_ml_model.joblib' # 模型將儲存/載入到這個檔案
LOOK_BACK = 4 # 用於 ML 模型預測的歷史結果數量（主要序列特徵數量）

# --- ML 資料準備的輔助函數 ---
def encode_result_for_ml(result):
    """將 B, P, T 編碼為用於 ML 特徵的 One-Hot 格式。"""
    if result == 'B': return [1, 0, 0]
    if result == 'P': return [0, 1, 0]
    if result == 'T': return [0, 0, 1]
    return [0, 0, 0] # 未知輸入的備用值

def detect_alternating_pattern(history_slice, window=8):
    """偵測歷史切片中的交替模式，返回一個介於 0 到 1 的值。
    現在可以指定窗口大小。
    """
    if len(history_slice) < window:
        return 0.5 # 歷史不足時返回中性值
    
    # 檢查最近 window 筆中的交替（不含和局，只看莊閒）
    relevant_history = [r for r in history_slice[-window:] if r in ['B', 'P']]
    if len(relevant_history) < 2:
        return 0.5 # 如果相關歷史太短，無法判斷
    
    alternations = 0
    for i in range(len(relevant_history) - 1):
        if relevant_history[i] != relevant_history[i+1]:
            alternations += 1
    return alternations / (len(relevant_history) - 1) if len(relevant_history) > 1 else 0.5

def detect_streak_pattern(history_slice, window=5):
    """偵測歷史切片中的連勝模式，返回一個介於 0 到 1 的值。
    現在可以指定窗口大小。
    """
    if len(history_slice) < 3: # 至少需要3筆才能開始判斷連勝
        return 0.5 # 歷史不足時返回中性值
    
    # 考慮最近的 `window` 筆作為潛在連勝判斷範圍
    relevant_slice = history_slice[-window:]

    current_streak = 0
    if relevant_slice:
        current_side = relevant_slice[-1]
        if current_side in ['B', 'P']: # 只對莊閒計連勝
            current_streak = 1
            for i in range(2, len(relevant_slice) + 1):
                if relevant_slice[-i] == current_side:
                    current_streak += 1
                else:
                    break
    
    # 正規化到 0-1 範圍內，最大連勝為 window
    return min(1.0, current_streak / float(window)) if window > 0 else 0.0

def get_max_streak_in_window(history_slice, outcome_type, window):
    """計算特定結果 (B/P) 在給定窗口內的最大連勝長度。"""
    if len(history_slice) < window:
        return 0.0
    
    max_s = 0
    current_s = 0
    for i in range(len(history_slice) - 1, -1, -1): # 從最新開始遍歷
        if history_slice[i] == outcome_type:
            current_s += 1
        else:
            max_s = max(max_s, current_s)
            current_s = 0
        if (len(history_slice) - i) >= window: # 超出窗口範圍則停止
            break
    max_s = max(max_s, current_s) # 處理最後一個連勝
    return min(1.0, max_s / float(window)) if window > 0 else 0.0 # 正規化


def get_outcome_ratios(history_slice, outcome_type):
    """計算特定結果 (B, P, T) 在給定歷史切片中的比例。"""
    if not history_slice:
        return 0.0
    count = history_slice.count(outcome_type)
    return count / len(history_slice)

def get_recent_outcome_ratios_features(history, window_sizes=[5, 10, 15, 20, 50, 80, 100]): # 擴展窗口大小
    """為不同時間窗口的莊、閒、和結果生成比例特徵。"""
    features = []
    for window in window_sizes:
        current_slice = history[-window:] if len(history) >= window else history[:]
        if not current_slice: # 如果歷史為空，避免除以零
            features.extend([0.33, 0.33, 0.34]) # 平均分佈
            continue
        
        features.append(get_outcome_ratios(current_slice, 'B'))
        features.append(get_outcome_ratios(current_slice, 'P'))
        features.append(get_outcome_ratios(current_slice, 'T'))
    
    # 加入所有歷史的總比例
    features.append(get_outcome_ratios(history, 'B'))
    features.append(get_outcome_ratios(history, 'P'))
    features.append(get_outcome_ratios(history, 'T'))
    return features

def get_gap_features(history, outcomes=['B', 'P', 'T'], max_gap_value=20):
    """計算距離上一次出現特定結果的局數。"""
    features = []
    for outcome in outcomes:
        gap = 0
        found = False
        for i in range(len(history) - 1, -1, -1):
            if history[i] == outcome:
                found = True
                break
            gap += 1
        # 正規化間隔，防止數值過大影響模型
        features.append(min(gap / float(max_gap_value), 1.0) if found else 1.0) # 如果未找到則為最大值
    return features

def prepare_training_data(history_data, look_back=LOOK_BACK):
    """
    從歷史數據中準備用於 ML 訓練的特徵 (X) 和標籤 (y)。
    X 將是之前結果的扁平化 One-Hot 編碼序列，並加入額外的規律特徵。
    y 將是數字標籤（基於 LabelEncoder 的 B->0, P->1, T->2 等）。
    """
    X = []
    y = []
    
    # 初始化 LabelEncoder 以處理目標標籤。這對於一致性至關重要。
    # 必須以一致的順序（B, P, T）擬合編碼器，以確保預測時的標籤對應正確。
    local_label_encoder = LabelEncoder()
    local_label_encoder.fit(['B', 'P', 'T']) # 確保一致的映射

    # 訓練需要至少 LOOK_BACK + 1 個樣本才能建立一個特徵-標籤對
    # 為了後續新的 features (如 recent_ratios_features)，確保歷史足夠長
    min_required_history = max(LOOK_BACK + 1, 100) # 至少需要100筆才能確保所有窗口特徵都有值
    if len(history_data) < min_required_history:
        print(f"訓練歷史數據不足。最低要求: {min_required_history} 筆紀錄。")
        return np.array([]), np.array([]), local_label_encoder

    for i in range(len(history_data) - look_back):
        # 提取 LOOK_BACK 數量的連續結果作為主要序列特徵
        features_sequence = history_data[i : i + look_back]
        encoded_features = []
        for res in features_sequence:
            encoded_features.extend(encode_result_for_ml(res))
        
        # 提取額外的全局規律特徵
        # 這些特徵基於當前時間點之前的完整歷史 (history_data[:i + look_back])，用於預測下一個結果
        current_context_for_features = history_data[:i + look_back]
        
        # 加入交替模式和連勝模式特徵 (使用不同窗口)
        encoded_features.append(detect_alternating_pattern(current_context_for_features, window=8))
        encoded_features.append(detect_alternating_pattern(current_context_for_features, window=15))
        encoded_features.append(detect_streak_pattern(current_context_for_features, window=5))
        encoded_features.append(detect_streak_pattern(current_context_for_features, window=10))

        # 加入不同時間窗口的莊、閒、和比例特徵
        recent_ratios_features = get_recent_outcome_ratios_features(current_context_for_features)
        encoded_features.extend(recent_ratios_features)

        # 加入最大連勝/連敗長度特徵
        encoded_features.append(get_max_streak_in_window(current_context_for_features, 'B', 20))
        encoded_features.append(get_max_streak_in_window(current_context_for_features, 'P', 20))
        encoded_features.append(get_max_streak_in_window(current_context_for_features, 'T', 20)) # 和局最大連勝

        # 加入結果間的距離特徵
        encoded_features.extend(get_gap_features(current_context_for_features))

        X.append(encoded_features)
        
        # 使用擬合過的 LabelEncoder 編碼下一個結果（標籤）
        y.append(local_label_encoder.transform([history_data[i + look_back]])[0])
        
    return np.array(X), np.array(y), local_label_encoder

# --- ML 模型管理 ---
def train_and_save_model(history_data):
    """訓練新的 ML 模型（使用隨機森林分類器）並將其儲存。"""
    global ml_model, ml_label_encoder
    
    # 訓練數據的最低要求現在更高了，以確保所有特徵都能被計算
    min_required_history = max(LOOK_BACK + 1, 100) # 至少需要100筆
    if len(history_data) < min_required_history:
        print(f"訓練歷史數據不足。最低要求: {min_required_history} 筆紀錄。")
        return False, f"訓練數據不足 ({len(history_data)} 筆紀錄)。最低要求: {min_required_history}。"

    X_train, y_train, current_label_encoder = prepare_training_data(history_data, LOOK_BACK)
    
    # 檢查是否有足夠的樣本和不同的類別進行訓練
    if len(X_train) == 0 or len(np.unique(y_train)) < 2:
        print("訓練數據不足或不同類別太少，無法有效訓練。")
        return False, "訓練數據不足或不同類別太少，無法有效訓練。"

    # 使用 RandomForestClassifier 作為更強大的模型
    # n_estimators: 樹的數量, random_state: 確保結果可重複
    # class_weight='balanced' 處理類別不平衡，例如和局較少
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', max_depth=10, min_samples_leaf=5) # 增加樹數量，限制深度和葉子節點大小避免過擬合
    
    try:
        model.fit(X_train, y_train)
    except Exception as e:
        print(f"模型擬合過程中發生錯誤: {e}")
        return False, f"模型擬合過程中發生錯誤: {e}"
    
    # 儲存模型和標籤編碼器
    try:
        joblib.dump({'model': model, 'label_encoder': current_label_encoder}, MODEL_FILE)
        ml_model = model # 更新全域模型
        ml_label_encoder = current_label_encoder # 更新全域標籤編碼器
        print(f"模型已訓練並儲存到 {MODEL_FILE}")
        return True, "模型已成功訓練。"
    except Exception as e:
        print(f"儲存模型時發生錯誤: {e}")
        return False, f"儲存模型時發生錯誤: {e}"

def load_ml_model():
    """載入 ML 模型和其標籤編碼器。
    如果找不到或載入失敗，則嘗試使用虛擬數據進行初始訓練。
    """
    global ml_model, ml_label_encoder
    try:
        if os.path.exists(MODEL_FILE):
            data = joblib.load(MODEL_FILE)
            ml_model = data['model']
            ml_label_encoder = data['label_encoder']
            print(f"ML 模型和標籤編碼器已從 {MODEL_FILE} 載入")
            return True
    except Exception as e:
        print(f"載入 ML 模型時發生錯誤: {e}。嘗試執行初始訓練。")
    
    # 如果載入失敗或模型檔案不存在，嘗試使用虛擬數據進行初始訓練
    print("找不到 ML 模型或載入錯誤，正在執行初始訓練。")
    # 提供一些虛擬數據以進行初始訓練，以防模型檔案不存在。
    # 這確保應用程式即使在沒有預先訓練歷史的情況下也能啟動。
    # 確保此虛擬歷史數據足夠長 (至少 min_required_history)
    dummy_history = ['B', 'P', 'B', 'T', 'P', 'B', 'P', 'T', 'B', 'P', 'B', 'T'] * 10 # 增加虛擬歷史長度
    dummy_history.extend(['B'] * 50) # 加入一些連勝/連敗模式
    dummy_history.extend(['P'] * 50)
    
    # 確保 dummy_history 達到最低要求，否則 train_and_save_model 會失敗
    min_len_for_dummy_train = max(LOOK_BACK + 1, 100) # 確保至少100筆
    while len(dummy_history) < min_len_for_dummy_train:
        dummy_history.append(random.choice(['B', 'P', 'T'])) # 隨機補充
    
    success, msg = train_and_save_model(dummy_history)
    if success:
        print("初始 ML 模型已成功訓練。")
        return True
    else:
        print(f"初始 ML 模型訓練失敗: {msg}。模型將無法用於預測。")
        ml_model = None # 如果訓練失敗，確保模型為 None
        ml_label_encoder = None
        return False

# --- 現有輔助函數 (用於「防鬼打牆」邏輯) ---
def detect_stuck_pattern(history, min_history=8):
    if len(history) < min_history:
        return False, None
    recent = history[-min_history:]
    if all(x == 'B' for x in recent):
        return True, 'B'
    if all(x == 'P' for x in recent):
        return True, 'P'
    b_count = recent.count('B')
    p_count = recent.count('P')
    if b_count >= 6:
        return True, 'B'
    if p_count >= 6:
        return True, 'P'
    return False, None

def avoid_stuck_prediction(raw_prediction, history):
    if len(history) < 8:
        return raw_prediction
    is_stuck, stuck_side = detect_stuck_pattern(history)
    if not is_stuck:
        return raw_prediction
    prob_b = raw_prediction['probB']
    prob_p = raw_prediction['probP']
    prob_t = raw_prediction['probT']
    
    # 根據用戶的原始邏輯調整機率
    if stuck_side == 'B' and prob_b > 0.6:
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = max(0.4, prob_b - adjustment)
        new_prob_p = min(0.55, prob_p + adjustment * 0.8)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
    elif stuck_side == 'P' and prob_p > 0.6:
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = min(0.55, prob_b + adjustment * 0.8)
        new_prob_p = max(0.4, prob_p - adjustment)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
    else:
        return raw_prediction # 沒有特定的鬼打牆調整適用

    # 調整後重新正規化
    total = new_prob_b + new_prob_p + new_prob_t
    if total > 0:
        return {
            'probB': new_prob_b / total,
            'probP': new_prob_p / total,
            'probT': new_prob_t / total
        }
    return {'probB': 0.33, 'probP': 0.33, 'probT': 0.34} # 如果總和為零則備用

# --- 後端子機器人邏輯 ---

def predict_ml_model_ai(history):
    """使用隨機森林模型進行預測 (Enhanced RandomForestAI)。"""
    # 預測需要足夠的歷史數據來計算所有特徵 (後端預測最低要求現在為 100 筆紀錄)
    min_required_history_for_predict = max(LOOK_BACK, 100)
    if len(history) < min_required_history_for_predict:
        # print(f"ML Model AI: 歷史數據不足 ({len(history)} 筆)。至少需要 {min_required_history_for_predict} 筆紀錄。")
        return None

    if ml_model is None or ml_label_encoder is None:
        # print("ML Model AI: ML 模型尚未準備好。")
        return None

    try:
        input_sequence = history[-LOOK_BACK:] 
        encoded_input = []
        for res in input_sequence:
            encoded_input.extend(encode_result_for_ml(res))
        
        # 添加額外的全局規律特徵，這些特徵基於完整的歷史數據
        current_context_for_features = history # 用於預測的上下文是全部歷史
        encoded_input.append(detect_alternating_pattern(current_context_for_features, window=8))
        encoded_input.append(detect_alternating_pattern(current_context_for_features, window=15))
        encoded_input.append(detect_streak_pattern(current_context_for_features, window=5))
        encoded_input.append(detect_streak_pattern(current_context_for_features, window=10))

        recent_ratios_features = get_recent_outcome_ratios_features(current_context_for_features)
        encoded_input.extend(recent_ratios_features)

        encoded_input.append(get_max_streak_in_window(current_context_for_features, 'B', 20))
        encoded_input.append(get_max_streak_in_window(current_context_for_features, 'P', 20))
        encoded_input.append(get_max_streak_in_window(current_context_for_features, 'T', 20)) 

        encoded_input.extend(get_gap_features(current_context_for_features))

        prediction_input = np.array([encoded_input])
        probabilities = ml_model.predict_proba(prediction_input)[0]
        
        prob_b, prob_p, prob_t = 0, 0, 0
        for i, class_name in enumerate(ml_label_encoder.classes_):
            if class_name == 'B': prob_b = probabilities[i]
            elif class_name == 'P': prob_p = probabilities[i]
            elif class_name == 'T': prob_t = probabilities[i]
        
        return {'b': prob_b, 'p': prob_p, 't': prob_t, 'name': 'Enhanced RandomForestAI'}
    except Exception as e:
        print(f"ML Model AI 預測錯誤: {e}")
        return None

def predict_statistical_pattern_ai(history, look_back_stat=4):
    """
    實現在後端的 Statistical Pattern RecognitionAI（n-gram + 平滑）。
    與前端邏輯類似。
    """
    n = len(history)
    K = min(5, look_back_stat) # 看 4~5 手
    if n < K:
        # print(f"StatisticalPatternAI: 歷史數據不足 ({n} 筆)。至少需要 {K} 筆紀錄。")
        return None

    tail = "".join(history[-K:])
    cnt = {'B': 1, 'P': 1, 'T': 1} # Laplace 平滑

    for i in range(n - K):
        key = "".join(history[i : i + K])
        nxt = history[i + K]
        if key == tail:
            cnt[nxt] = cnt.get(nxt, 0) + 1
    
    # 近期基準分佈（近 50 手）
    recent = history[-50:]
    if len(recent) > 0:
        b_r = recent.count('B') + 1
        p_r = recent.count('P') + 1
        t_r = recent.count('T') + 1
        cnt['B'] += 0.5 * b_r / len(recent)
        cnt['P'] += 0.5 * p_r / len(recent)
        cnt['T'] += 0.2 * t_r / len(recent)

    b, p, t = cnt['B'], cnt['P'], cnt['T']
    s = b + p + t
    if s == 0:
        return {'b': 0.33, 'p': 0.33, 't': 0.34, 'name': 'StatisticalPatternAI'}
    
    return {'b': b/s, 'p': p/s, 't': t/s, 'name': 'StatisticalPatternAI'}


def predict_big_road_analysis_ai(history):
    """
    基於百家樂大路觀察的啟發式預測。
    嘗試模擬部分大路分析的「俚語規律」。
    """
    if len(history) < 10: # 需要更多歷史來判斷複雜模式
        # print(f"BigRoadAnalysisAI: 歷史數據不足 ({len(history)} 筆)。至少需要 10 筆紀錄。")
        return None

    # 只考慮莊閒結果進行模式分析，忽略和局，以便更好地識別莊閒模式
    relevant_history_bp = [r for r in history if r in ['B', 'P']]
    if len(relevant_history_bp) < 6: # 需要更多莊閒結果才能判斷
        # print(f"BigRoadAnalysisAI: 莊閒歷史數據不足 ({len(relevant_history_bp)} 筆)。至少需要 6 筆莊閒紀錄。")
        return None

    probs = {'B': 0.33, 'P': 0.33, 'T': 0.34} # 初始平均機率

    # 獲取最近的莊閒序列
    last_bp_sequence = relevant_history_bp[-min(len(relevant_history_bp), 15):] # 看最近最多15手莊閒結果

    # 1. 長龍趨勢 (Long Streak / 長莊長閒)
    # 如果最近4個莊閒結果都是B
    if len(last_bp_sequence) >= 4 and all(x == 'B' for x in last_bp_sequence[-4:]):
        probs['B'] = max(probs['B'], 0.75) # 提高莊的機率
        probs['P'] = min(probs['P'], 0.15)
        probs['T'] = min(probs['T'], 0.10)
        # print("BigRoadAnalysisAI: Detected strong B-streak.")
    # 如果最近4個莊閒結果都是P
    elif len(last_bp_sequence) >= 4 and all(x == 'P' for x in last_bp_sequence[-4:]):
        probs['P'] = max(probs['P'], 0.75) # 提高閒的機率
        probs['B'] = min(probs['B'], 0.15)
        probs['T'] = min(probs['T'], 0.10)
        # print("BigRoadAnalysisAI: Detected strong P-streak.")

    # 2. 單跳趨勢 (Single Alternation / 莊閒跳) - BPBP... 或 PBPB...
    # 判斷最後4手是否是嚴格的交替模式
    elif len(last_bp_sequence) >= 4 and \
         last_bp_sequence[-1] != last_bp_sequence[-2] and \
         last_bp_sequence[-2] != last_bp_sequence[-3] and \
         last_bp_sequence[-3] != last_bp_sequence[-4]:
        
        if last_bp_sequence[-1] == 'B': # 當前是B，預計下一手是P (B P B P)
            probs['P'] = max(probs['P'], 0.65)
            probs['B'] = min(probs['B'], 0.25)
            probs['T'] = min(probs['T'], 0.10)
            # print("BigRoadAnalysisAI: Detected B-P alternation, predicting P.")
        elif last_bp_sequence[-1] == 'P': # 當前是P，預計下一手是B (P B P B)
            probs['B'] = max(probs['B'], 0.65)
            probs['P'] = min(probs['P'], 0.25)
            probs['T'] = min(probs['T'], 0.10)
            # print("BigRoadAnalysisAI: Detected P-B alternation, predicting B.")
    
    # 3. 雙跳趨勢 (Double Alternation / 雙龍入洞) - BB PP BB PP...
    # 判斷最後6手是否是嚴格的雙跳模式
    elif len(last_bp_sequence) >= 6 and \
         last_bp_sequence[-1] == last_bp_sequence[-2] and \
         last_bp_sequence[-3] == last_bp_sequence[-4] and \
         last_bp_sequence[-5] == last_bp_sequence[-6] and \
         last_bp_sequence[-1] != last_bp_sequence[-3]: # 確保是莊閒雙跳
        
        if last_bp_sequence[-1] == 'B': # 最近是BB，預計PP
            probs['P'] = max(probs['P'], 0.70)
            probs['B'] = min(probs['B'], 0.20)
            probs['T'] = min(probs['T'], 0.10)
            # print("BigRoadAnalysisAI: Detected BB-PP alternation, predicting P.")
        elif last_bp_sequence[-1] == 'P': # 最近是PP, 預計BB
            probs['B'] = max(probs['B'], 0.70)
            probs['P'] = min(probs['P'], 0.20)
            probs['T'] = min(probs['T'], 0.10)
            # print("BigRoadAnalysisAI: Detected PP-BB alternation, predicting B.")
            
    # 4. 「一公兩母」或「一房兩廳」（簡化為追蹤前兩列規律）
    # 概念是判斷上一列的勝者是否在這一列再次出現並形成新的一雙
    # 例子: B P P (P剛出現, B是前一列的勝者, 傾向於跟P)
    #       P B B (B剛出現, P是前一列的勝者, 傾向於跟B)
    if len(last_bp_sequence) >= 3:
        current_last = last_bp_sequence[-1]
        prev_last = last_bp_sequence[-2]
        prev_prev_last = last_bp_sequence[-3]

        # 如果是 XXY (例如 BB P, PP B) 模式，Y 可能繼續出現
        if current_last != prev_last and prev_last == prev_prev_last:
            if current_last == 'P' and prev_last == 'B': # B B P，預計 P
                if probs['P'] < 0.6:
                    probs['P'] = max(probs['P'], 0.6); probs['B'] = min(probs['B'], 0.3); probs['T'] = min(probs['T'], 0.1)
                    # print("BigRoadAnalysisAI: Detected XXY (BBP), leaning P.")
            elif current_last == 'B' and prev_last == 'P': # P P B，預計 B
                if probs['B'] < 0.6:
                    probs['B'] = max(probs['B'], 0.6); probs['P'] = min(probs['P'], 0.3); probs['T'] = min(probs['T'], 0.1)
                    # print("BigRoadAnalysisAI: Detected XXY (PPB), leaning B.")

        # 如果是 XYX (例如 B P B, P B P) 模式，X 可能繼續出現
        elif current_last == prev_prev_last and current_last != prev_last:
            if current_last == 'B' and prev_last == 'P': # B P B，預計 B
                if probs['B'] < 0.6:
                    probs['B'] = max(probs['B'], 0.6); probs['P'] = min(probs['P'], 0.3); probs['T'] = min(probs['T'], 0.1)
                    # print("BigRoadAnalysisAI: Detected XYX (BPB), leaning B.")
            elif current_last == 'P' and prev_last == 'B': # P B P，預計 P
                if probs['P'] < 0.6:
                    probs['P'] = max(probs['P'], 0.6); probs['B'] = min(probs['B'], 0.3); probs['T'] = min(probs['T'], 0.1)
                    # print("BigRoadAnalysisAI: Detected XYX (PBP), leaning P.")


    # 正規化機率
    total_prob = probs['B'] + probs['P'] + probs['T']
    if total_prob == 0: # 避免除以零
        return {'b': 0.33, 'p': 0.33, 't': 0.34, 'name': 'BigRoadAnalysisAI'}

    return {'b': probs['B']/total_prob, 'p': probs['P']/total_prob, 't': probs['T']/total_prob, 'name': 'BigRoadAnalysisAI'}


def fuse_backend_bots(predictions, weights={
    'Enhanced RandomForestAI': 0.5, # 給予隨機森林較高權重
    'StatisticalPatternAI': 0.2,    # 統計模式
    'BigRoadAnalysisAI': 0.3        # 百家樂「俚語規律」的大路分析
}):
    """
    融合後端不同 AI 的預測結果。
    predictions 是一個包含各 AI 預測結果字典的列表。
    """
    total_b, total_p, total_t = 0, 0, 0
    total_weight = 0

    for pred in predictions:
        if pred and pred.get('b') is not None and pred.get('p') is not None and pred.get('t') is not None:
            name = pred.get('name', 'UnknownAI')
            weight = weights.get(name, 0) # 如果沒有設定權重，則為0
            
            total_b += pred['b'] * weight
            total_p += pred['p'] * weight
            total_t += pred['t'] * weight
            total_weight += weight
    
    if total_weight == 0:
        return {'b': 0.33, 'p': 0.33, 't': 0.34, 'name': 'BackendFusionAI'} # 沒有有效預測，返回平均

    b = total_b / total_weight
    p = total_p / total_weight
    t = total_t / total_weight

    return {'b': b, 'p': p, 't': t, 'name': 'BackendFusionAI'}

# --- Flask 端點 ---
@app.route('/predict', methods=['POST'])
def predict():
    """
    使用後端融合的多個 AI 模型進行預測。
    """
    try:
        data = request.json
        history = data.get('history', [])
        
        # 載入模型 (如果還沒載入或丟失)
        if ml_model is None or ml_label_encoder is None:
            if not load_ml_model(): 
                return jsonify({'error': '後端 ML 模型尚未準備好。請確保已進行訓練。', 'probB': 0.33, 'probP': 0.33, 'probT': 0.34}), 503
        
        # 收集所有後端子機器人的預測
        backend_predictions = []
        
        # 1. Enhanced RandomForestAI (ML 模型)
        rf_pred = predict_ml_model_ai(history)
        if rf_pred:
            backend_predictions.append(rf_pred)

        # 2. Statistical Pattern AI
        stat_pred = predict_statistical_pattern_ai(history)
        if stat_pred:
            backend_predictions.append(stat_pred)

        # 3. Big Road Analysis AI (強化版，包含俚語規律)
        big_road_pred = predict_big_road_analysis_ai(history)
        if big_road_pred:
            backend_predictions.append(big_road_pred)

        # 融合所有子機器人的預測
        final_fused_prediction = fuse_backend_bots(backend_predictions)
        
        # 將融合後的機率重新包裝為原始 predict 函數預期的格式
        result = {
            'probB': final_fused_prediction['b'],
            'probP': final_fused_prediction['p'],
            'probT': final_fused_prediction['t']
        }
        
        # 套用防鬼打牆預測 (用戶的原始啟發式) - 最後一道防線
        result = avoid_stuck_prediction(result, history)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"/predict 端點發生錯誤: {e}")
        return jsonify({'error': str(e), 'probB': 0.45, 'probP': 0.45, 'probT': 0.1}), 500

@app.route('/train', methods=['POST'])
def train_model_endpoint():
    """觸發 ML 模型訓練的端點，並提供歷史數據。"""
    try:
        data = request.json
        history = data.get('history', [])
        
        if not history:
            return jsonify({'status': 'error', 'message': '未提供訓練歷史數據。'}), 400
        
        success, message = train_and_save_model(history)
        if success:
            return jsonify({'status': 'success', 'message': message})
        else:
            # 如果訓練失敗，回傳錯誤訊息和適當的狀態碼
            return jsonify({'status': 'error', 'message': message}), 500
            
    except Exception as e:
        print(f"/train 端點發生錯誤: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """健康檢查端點。"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.8', # 更新版本以反映更強的百家樂俚語規律整合
        'ml_model_loaded': ml_model is not None,
        'anti_stuck_feature': 'enabled',
        'model_look_back': LOOK_BACK,
        'features_enhanced': 'true',
        'feature_detail': 'Backend now fuses Enhanced RandomForestAI, StatisticalPatternAI, and greatly improved BigRoadAnalysisAI with Baccarat slang patterns.',
        'ml_model_type': 'RandomForestClassifier' # 主要 ML 模型類型
    })

@app.route('/')
def home():
    """提供 API 資訊的首頁端點。"""
    return jsonify({
        'message': '百家樂 AI 預測 API',
        'status': '運作中',
        'endpoints': {
            '/predict': 'POST - 使用 ML 模型根據歷史預測下一個結果。',
            '/train': 'POST - 使用提供的歷史數據訓練或重新訓練 ML 模型。',
            '/health': 'GET - 健康檢查和模型狀態。',
            '/': 'GET - API 資訊。'
        },
        'note': '後端現在整合多個 AI (強化隨機森林、統計模式、以及大幅強化的百家樂俚語規律分析) 並進行融合預測。'
    })

if __name__ == '__main__':
    # 應用程式啟動時嘗試載入 ML 模型。
    # 如果模型檔案不存在或載入失敗，將會訓練一個初始模型。
    load_ml_model() 
    
    port = int(os.environ.get('PORT', 5000))
    # debug=False 用於生產環境
    app.run(host='0.0.0.0', port=port, debug=False)