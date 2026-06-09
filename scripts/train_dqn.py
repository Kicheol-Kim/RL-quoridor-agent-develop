import os
import sys

# 현재 스크립트(train_dqn.py)의 부모 폴더(프로젝트 최상단)를 파이썬 경로에 강제로 추가합니다.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from env.quoridor_env import QuoridorEnv

def train_dqn_agent():
    print("🚀 쿼리도 DQN 에이전트 학습을 준비합니다...")
    
    # 1. 로그 및 모델을 저장할 폴더 생성
    log_dir = "./logs/dqn/"
    os.makedirs(log_dir, exist_ok=True)
    
    # 2. 학습용 환경과 평가용 환경 세팅 (Monitor 래퍼로 보상 기록)
    env = Monitor(QuoridorEnv(), log_dir)
    eval_env = Monitor(QuoridorEnv(), log_dir)
    
    # 3. 평가 콜백 (10,000 스텝마다 평가하여 가장 성능이 좋은 모델을 자동 저장)
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=log_dir,
        log_path=log_dir, 
        eval_freq=10000,
        deterministic=True, 
        render=False
    )
    
    # 4. DQN 모델 정의 (MlpPolicy: 140차원 1D 벡터 입력에 적합한 완전연결신경망)
    model = DQN(
        "MlpPolicy", 
        env, 
        learning_rate=1e-4,         # 학습률
        buffer_size=50000,          # 리플레이 버퍼 크기 (과거 경험 기억)
        learning_starts=1000,       # 최초 1000 스텝은 무작위 탐험만 수행
        batch_size=64,              # 한 번에 학습할 데이터 크기
        gamma=0.99,                 # 미래 보상 할인율
        exploration_fraction=0.5,   # 전체 학습의 50% 동안 엡실론(탐험율)을 서서히 줄임
        exploration_initial_eps=1.0,# 처음엔 100% 무작위 행동
        exploration_final_eps=0.05, # 마지막엔 5% 확률로만 무작위 행동
        verbose=1,                  # 터미널에 진행 상황 출력
        tensorboard_log="./tensorboard/dqn/" # 텐서보드 시각화 로그 저장
    )
    
    # 5. 본격적인 학습 시작 (10만 타임스텝)
    print("🔥 학습을 시작합니다! (총 100,000 스텝)")
    model.learn(total_timesteps=100000, callback=eval_callback)
    
    # 6. 최종 모델 저장
    model.save("./logs/dqn/dqn_quoridor_final")
    print("✅ DQN 학습 및 저장이 완료되었습니다!")

if __name__ == "__main__":
    train_dqn_agent()