import os
import sys
import numpy as np
from collections import Counter

# 부모 경로 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from env.quoridor_env import QuoridorEnv

def mask_fn(env):
    return env.unwrapped.action_masks()

def analyze_openings(model_path, num_games=1000, opening_depth=5):
    """
    에이전트의 초반 수순(오프닝) 패턴을 통계적으로 분석합니다.
    - opening_depth: 초반 몇 수까지를 오프닝으로 볼 것인지 (기본 5수)
    """
    print(f"🔍 모델 로딩 중... ({model_path})")
    if not os.path.exists(model_path + ".zip"):
        print("❌ 모델 파일을 찾을 수 없습니다. 경로를 확인하세요.")
        return
        
    env = QuoridorEnv()
    env = ActionMasker(env, mask_fn)
    model = MaskablePPO.load(model_path, env=env)
    
    opening_patterns = []
    
    print(f"🎮 {num_games}번의 게임을 시뮬레이션하며 오프닝을 수집합니다...")
    
    for ep in range(num_games):
        obs, _ = env.reset()
        done = False
        truncated = False
        
        current_opening = []
        
        while not (done or truncated) and len(current_opening) < opening_depth:
            # PPO 에이전트의 행동 예측
            valid_masks = env.unwrapped.action_masks()
            action, _ = model.predict(obs, action_masks=valid_masks, deterministic=True)
            
            # 행동 기록 (보기 쉽게 문자열로 변환)
            action_name = decode_action(action)
            current_opening.append(action_name)
            
            obs, _, done, truncated, _ = env.step(action)
            
        # 수집된 오프닝 패턴을 튜플로 묶어서 리스트에 저장 (Hashing을 위함)
        opening_patterns.append(tuple(current_opening))
        
        if (ep + 1) % 100 == 0:
            print(f" - {ep + 1}/{num_games} 게임 완료...")

    # 빈도수 계산
    pattern_counts = Counter(opening_patterns)
    
    print("\n" + "="*50)
    print(f"🏆 상위 5개 오프닝 패턴 분석 결과 (총 {num_games}게임, 첫 {opening_depth}수 기준)")
    print("="*50)
    
    for rank, (pattern, count) in enumerate(pattern_counts.most_common(5), 1):
        percentage = (count / num_games) * 100
        pattern_str = " ➔ ".join(pattern)
        print(f"{rank}위 ({percentage:.1f}%, {count}회): {pattern_str}")
        
def decode_action(action_idx):
    """숫자로 된 행동 인덱스를 사람이 읽기 쉬운 문자열로 변환합니다."""
    if action_idx == 0: return "이동(상)"
    elif action_idx == 1: return "이동(하)"   # P1 기준 목표 방향 (전진)
    elif action_idx == 2: return "이동(좌)"
    elif action_idx == 3: return "이동(우)"
    elif 4 <= action_idx <= 7: return "이동(대각선)"
    elif 8 <= action_idx <= 71: 
        # 가로 벽 설치 (총 64개: 8x8)
        w_idx = action_idx - 8
        r, c = w_idx // 8, w_idx % 8
        return f"가로벽({r},{c})"
    elif 72 <= action_idx <= 135:
        # 세로 벽 설치 (총 64개)
        w_idx = action_idx - 72
        r, c = w_idx // 8, w_idx % 8
        return f"세로벽({r},{c})"
    return f"알수없음({action_idx})"

if __name__ == "__main__":
    # 분석할 베스트 모델 경로 지정 (가장 최근 세대의 모델을 추천합니다)
    TARGET_MODEL = "./logs/selfplay_ppo/gen_3/best_model"
    
    # 1000판을 돌려서 첫 5수의 패턴을 분석
    analyze_openings(TARGET_MODEL, num_games=1000, opening_depth=5)