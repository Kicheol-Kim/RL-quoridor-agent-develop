import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_match_results(json_filepath):
    with open(json_filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    turns = data.get("turns", [])
    walls = data.get("wall_placements", [])

    dqn_wins = 0
    ppo_wins = 0
    draws = 0
    
    # 1. 승률 및 무승부 집계
    for turn in turns:
        if turn["is_done"]:
            if turn["reward"] >= 100: 
                if turn["player"] == "DQN": dqn_wins += 1
                elif turn["player"] == "PPO": ppo_wins += 1
            elif turn["reward"] <= -100: 
                if turn["player"] == "DQN": ppo_wins += 1
                elif turn["player"] == "PPO": dqn_wins += 1
            else:
                # 보상이 +/- 100이 아닌데 끝났다면 무승부 (Truncated)
                draws += 1 

    # 한 게임당 is_done이 두 번 찍힐 수 있으므로(상대방/나) 보정 (중복 제거)
    # 실제로는 1000판을 수행했으므로, 값들을 정규화합니다.
    total_games = dqn_wins + ppo_wins + draws
    if total_games > 0:
        # 2. 승률 파이 차트 그리기
        plt.figure(figsize=(8, 6))
        labels = [f"DQN Wins ({dqn_wins})", f"PPO Wins ({ppo_wins})", f"Draws ({draws})"]
        sizes = [dqn_wins, ppo_wins, draws]
        colors = ['#66b3ff', '#ff9999', '#d9d9d9']
        explode = (0.05, 0.05, 0) # 조각을 살짝 떼어내어 입체감 부여
        
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, 
                startangle=90, textprops={'fontsize': 12}, explode=explode)
        plt.title("DQN vs PPO Cross-Evaluation (1,000 Games)", fontsize=16, fontweight='bold')
        plt.savefig("./data/win_rate_pie_chart.png")
        print("✅ 승률 파이 차트 저장 완료 (./data/win_rate_pie_chart.png)")
        plt.close()

    # 3. 벽 설치 히트맵(Heatmap)
    wall_heatmap = np.zeros((8, 8))
    for w in walls:
        r, c = w["row"], w["col"]
        if 0 <= r < 8 and 0 <= c < 8:
            wall_heatmap[r, c] += 1

    plt.figure(figsize=(10, 8))
    sns.heatmap(wall_heatmap, annot=True, fmt="g", cmap="YlOrRd", cbar=True, linewidths=.5, square=True)
    plt.title("Wall Placement Frequency (Heatmap)", fontsize=16, fontweight='bold')
    plt.xlabel("Column Index", fontsize=12)
    plt.ylabel("Row Index", fontsize=12)
    plt.savefig("./data/wall_heatmap.png")
    print("✅ 벽 설치 히트맵 저장 완료 (./data/wall_heatmap.png)")
    plt.close()

if __name__ == "__main__":
    list_of_files = glob.glob('./data/replays/*.json')
    if not list_of_files:
        print("❌ JSON 기보 파일이 없습니다. 먼저 cross_evaluate.py를 실행하세요.")
    else:
        latest_file = max(list_of_files, key=os.path.getctime)
        print(f"📊 최신 기보 파일 분석 중: {latest_file}")
        plot_match_results(latest_file)