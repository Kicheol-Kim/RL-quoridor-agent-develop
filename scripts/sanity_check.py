# sanity_check.py
# 환경 검증용 실행파일

import sys
import os
# ⭐️ 현재 파일(scripts/sanity_check.py)의 부모 폴더(최상단) 경로를 파이썬 경로에 추가합니다.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from env.quoridor_env import QuoridorEnv # 환경 경로에 맞게 import 수정 필요


def run_sanity_check(episodes=1000):
    print(f"🚀 쿼리도 환경 스트레스 테스트 시작 ({episodes} 에피소드)")
    env = QuoridorEnv()
    
    success_count = 0
    error_count = 0
    total_steps = 0

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        steps = 0
        
        while not (done or truncated):
            # 1. Action Masking을 통해 현재 가능한 행동(True)만 필터링
            valid_masks = env.action_masks()
            valid_action_indices = np.where(valid_masks == True)[0]
            
            if len(valid_action_indices) == 0:
                print(f"❌ 에피소드 {ep}: 가능한 행동이 없습니다! (BFS/규칙 버그 의심)")
                error_count += 1
                break
                
            # 2. 가능한 행동 중 무작위로 하나 선택 (랜덤 플레이)
            action = np.random.choice(valid_action_indices)
            
            # 3. 환경에 행동 적용
            obs, reward, done, truncated, info = env.step(action)
            steps += 1
            
            # 4. 반칙(에러)이 발생했는지 확인
            if "error" in info:
                print(f"❌ 에피소드 {ep}: 반칙 발생! info={info}")
                error_count += 1
                break
                
        total_steps += steps
        if done or truncated:
            success_count += 1
            
        if (ep + 1) % 100 == 0:
            print(f"진행 상황: {ep + 1}/{episodes} 완료...")

    print("-" * 40)
    print(f"🏁 테스트 종료 완료")
    print(f"총 플레이한 턴 수: {total_steps}")
    print(f"성공적으로 종료된 게임: {success_count} / {episodes}")
    print(f"발생한 에러: {error_count} 개")
    
    if error_count == 0:
        print("✅ 완벽합니다! 환경에 치명적인 룰 엔진 버그가 없습니다.")
    else:
        print("⚠️ 에러가 발생했습니다. rule_engine.py의 BFS나 겹침 판정 로직을 디버깅해야 합니다.")

if __name__ == "__main__":
    run_sanity_check(1000)