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

def create_ppo_model(env, tensorboard_log=None):
    """
    동일한 하이퍼파라미터로 MaskablePPO 모델을 생성하는 공통 함수입니다.
    이곳의 파라미터를 바꾸면 단독 학습과 셀프 플레이 학습에 동시에 적용됩니다.
    """
    return MaskablePPO(
        "MlpPolicy", 
        env, 
        gamma=0.99,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        verbose=1, 
        tensorboard_log=tensorboard_log
    )

def train_ppo_agent():
    print("🚀 쿼리도 PPO(Maskable) 에이전트 학습을 준비합니다...")
    
    log_dir = "./logs/ppo/"
    os.makedirs(log_dir, exist_ok=True)
    
    env = QuoridorEnv()
    env = Monitor(env, log_dir)
    env = ActionMasker(env, mask_fn)  
    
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
    
    # ⭐️ 수정: 공통 생성 함수 호출
    model = create_ppo_model(env, tensorboard_log="./tensorboard")
    print("🔥 PPO 학습을 시작합니다! (총 100,000 스텝)")
    model.learn(total_timesteps=100000, callback=eval_callback)
    model.save(os.path.join(log_dir, "ppo_quoridor_final"))

if __name__ == "__main__":
    train_ppo_agent()