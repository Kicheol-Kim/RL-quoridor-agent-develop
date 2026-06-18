# train_selfplay.py

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from env.quoridor_env import QuoridorEnv

# ⭐️ [추가] train_ppo 파일에서 공통 함수와 마스크 함수를 임포트합니다.
from scripts.train_ppo import create_ppo_model, mask_fn

def train_self_play(generations=10, timesteps_per_gen=100000):
    base_log_dir = "./logs/selfplay_ppo/"
    tb_log_dir = "./tensorboard"
    os.makedirs(base_log_dir, exist_ok=True)
    os.makedirs(tb_log_dir, exist_ok=True)
    
    current_opponent = None 
    ppo_best_model_path = "./logs/ppo/best_model" 
    
    if os.path.exists(ppo_best_model_path + ".zip"):
        print(f"🔥 기존 PPO 베스트 모델 발견! 1세대 상대로 지정합니다: {ppo_best_model_path}.zip")
        current_opponent = MaskablePPO.load(ppo_best_model_path)
    else:
        print("⚠️ 기존 PPO 베스트 모델을 찾을 수 없어 '랜덤 샌드백(Random)' 상태로 시작합니다.")
    
    for gen in range(generations):
        print(f"\n{'='*50}")
        print(f"🚀 [{gen+1} 세대] 학습을 시작합니다! (상대: {'Random' if current_opponent is None else f'Gen_{gen-1} Best Model'})")
        print(f"{'='*50}")
        
        gen_log_dir = os.path.join(base_log_dir, f"gen_{gen}")
        os.makedirs(gen_log_dir, exist_ok=True)
        
        env = QuoridorEnv(opponent_model=current_opponent)
        env = Monitor(env, gen_log_dir)
        env = ActionMasker(env, mask_fn)
        
        eval_env = QuoridorEnv(opponent_model=current_opponent)
        eval_env = Monitor(eval_env, gen_log_dir)
        eval_env = ActionMasker(eval_env, mask_fn)
        
        eval_callback = EvalCallback(
            eval_env, 
            best_model_save_path=gen_log_dir,
            log_path=gen_log_dir, 
            eval_freq=10000,
            deterministic=True, 
            render=False
        )
        
        # ⭐️ [수정 포인트] 모델 생성 부분을 train_ppo의 함수로 대체!
        if gen == 0:
            # 0세대 진입 시 공통 구조로 새 에이전트 생성
            model = create_ppo_model(env, tensorboard_log=tb_log_dir)
        else:
            # 다음 세대들은 이전 세대 최고 가중치(best_model)를 계승하여 이어 학습
            prev_best_model_path = os.path.join(base_log_dir, f"gen_{gen-1}", "best_model.zip")
            model = MaskablePPO.load(
                prev_best_model_path, 
                env=env, 
                tensorboard_log=tb_log_dir
            )
        
        # 4. 학습 진행
        model.learn(
            total_timesteps=timesteps_per_gen, 
            callback=eval_callback, 
            tb_log_name=f"SelfPlay_PPO/gen_{gen}", 
            reset_num_timesteps=False            
        )
        
        current_opponent = MaskablePPO.load(os.path.join(gen_log_dir, "best_model.zip"))

if __name__ == "__main__":
    train_self_play(generations=5, timesteps_per_gen=100000)