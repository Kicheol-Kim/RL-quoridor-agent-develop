# cross_evaluate.py
# 대국 시뮬레이션. DQN과 PPO 모델을 불러와서 1000게임씩 대결시키고 승률을 기록합니다.
# 또한 MatchLogger를 활용하여 각 게임의 행동과 보상을 JSON으로 저장하여 나중에 분석할 수 있도록 합니다.
# 최종적으로 승률 파이 차트와 벽 설치 히트맵을 그리는 plot_result.py로 분석할 수 있는 데이터를 생성합니다.

import os
import sys
import numpy as np
import random

# 부모 폴더(최상단) 경로 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import DQN
from sb3_contrib import MaskablePPO
from env.quoridor_env import QuoridorEnv
from recorder.match_logger import MatchLogger

def evaluate_models(num_games=1000):
    
    dqn_model = DQN.load("./logs/dqn/dqn_quoridor_final")
    ppo_model = MaskablePPO.load("./logs/ppo/ppo_quoridor_final")
    ppo_gen0_model = MaskablePPO.load("./logs/ppo/ppo_quoridor_gen0")
    ppo_gen1_model = MaskablePPO.load("./logs/ppo/ppo_quoridor_gen1")
    ppo_gen2_model = MaskablePPO.load("./logs/ppo/ppo_quoridor_gen2")
    ppo_gen3_model = MaskablePPO.load("./logs/ppo/ppo_quoridor_gen3")
    ppo_gen4_model = MaskablePPO.load("./logs/ppo/ppo_quoridor_gen4")
    

    print(f"⚔️ [DQN vs PPO] 세기의 대결을 시작합니다! (총 {num_games} 게임)")
    
    env = QuoridorEnv()
    logger = MatchLogger()
    
    dqn_wins = 0
    ppo_wins = 0
    draws = 0

    # ⭐️ 수정됨: 로거 초기화를 반복문 밖으로 빼서 1000게임이 모두 한 곳에 누적되게 합니다.
    logger.reset()

    for game in range(num_games):
        obs, _ = env.reset()
        
        dqn_is_player_1 = bool(random.getrandbits(1))
        
        done = False
        truncated = False
        
        while not (done or truncated):
            valid_masks = env.action_masks()
            
            current_model = dqn_model if dqn_is_player_1 else ppo_model
            current_name = "DQN" if dqn_is_player_1 else "PPO"
            
            if current_name == "PPO":
                action, _ = current_model.predict(obs, action_masks=valid_masks, deterministic=True)
            else:
                action, _ = current_model.predict(obs, deterministic=True)
                if not valid_masks[action]: 
                    valid_idx = np.where(valid_masks == True)[0]
                    action = np.random.choice(valid_idx)
                    
            next_obs, reward, done, truncated, info = env.step(action)
            logger.log_turn(player_type=current_name, action_idx=action, reward=reward, is_done=(done or truncated))
            
            obs = next_obs
            
            if done:
                if reward == 100:
                    if current_name == "DQN": dqn_wins += 1
                    else: ppo_wins += 1
                elif reward == -100:
                    if current_name == "DQN": ppo_wins += 1
                    else: dqn_wins += 1
                break
            
            if truncated: # 무승부(턴 수 초과) 발생 시
                draws += 1
                break
                
        if (game + 1) % 100 == 0:
            print(f"진행 상황: {game + 1}/{num_games} | DQN 승: {dqn_wins} | PPO 승: {ppo_wins} | 무승부: {draws}")

    # 모든 게임 종료 후 단 한 번만 JSON을 저장합니다.
    logger.save_log(file_prefix="cross_eval_final_1000")

    print("-" * 40)
    print("🏆 대결 결과 요약 🏆")
    print(f"총 게임 수: {num_games}")
    print(f"DQN 승리: {dqn_wins} ({dqn_wins/num_games*100:.1f}%)")
    print(f"PPO 승리: {ppo_wins} ({ppo_wins/num_games*100:.1f}%)")
    print(f"무승부: {draws} ({draws/num_games*100:.1f}%)")

if __name__ == "__main__":
    evaluate_models(1000)