import os
import sys

# 부모 폴더(최상단) 경로 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from env.quoridor_env import QuoridorEnv

# MaskablePPO에게 환경의 마스킹 함수를 전달하는 헬퍼 함수
def mask_fn(env):
    return env.unwrapped.action_masks()

def train_ppo_agent():
    print("🚀 쿼리도 PPO(Maskable) 에이전트 학습을 준비합니다...")
    
    log_dir = "./logs/ppo/"
    os.makedirs(log_dir, exist_ok=True)
    
    # 1. 학습 환경 세팅 및 ActionMasker 래핑
    env = QuoridorEnv()
    env = Monitor(env, log_dir)
    env = ActionMasker(env, mask_fn)  # ⭐️ PPO가 불가능한 행동을 차단하도록 돕는 핵심 줄
    
    # 2. 평가 환경 세팅
    eval_env = QuoridorEnv()
    eval_env = Monitor(eval_env, log_dir)
    eval_env = ActionMasker(eval_env, mask_fn)
    
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=log_dir,
        log_path=log_dir, 
        eval_freq=10000,
        deterministic=True, 
        render=False
    )
    
    # 3. MaskablePPO 모델 정의
    model = MaskablePPO(
        "MlpPolicy", 
        env, 
        learning_rate=3e-4,
        n_steps=2048,           # PPO가 한 번 업데이트하기 전에 수집할 경험의 양
        batch_size=64,
        gamma=0.99,
        verbose=1,
        tensorboard_log="./tensorboard/ppo/"
    )
    
    # 4. 본격적인 학습 시작 (동일하게 10만 타임스텝)
    print("🔥 PPO 학습을 시작합니다! (총 100,000 스텝)")
    model.learn(total_timesteps=100000, callback=eval_callback)
    
    # 5. 최종 모델 저장
    model.save("./logs/ppo/ppo_quoridor_final")
    print("✅ PPO 학습 및 저장이 완료되었습니다!")

if __name__ == "__main__":
    train_ppo_agent()