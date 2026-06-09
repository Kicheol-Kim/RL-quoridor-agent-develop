import json
import os
from datetime import datetime

class MatchLogger:
    def __init__(self):
        self.reset()
        
    def reset(self):
        """새로운 게임(에피소드)을 시작할 때 기록을 초기화합니다."""
        self.match_data = {
            "metadata": {
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "agent_algorithm": "Unknown",
                "opponent_algorithm": "Unknown"
            },
            "turns": [],          # 매 턴의 상세 기록
            "wall_placements": [] # 히트맵용 벽 설치 좌표만 따로 모아둔 리스트
        }
        self.current_turn = 0

    def log_turn(self, player_type, action_idx, reward, is_done):
        """
        매 턴이 끝날 때마다 호출되어 행동을 기록합니다.
        player_type: 'Agent1' (ex: DQN/PPO) 또는 'Agent2' (ex: Random)
        """
        self.current_turn += 1
        
        # 1. 행동 디코딩 (이동인지 벽 설치인지 분석)
        action_type = "MOVE"
        wall_info = None
        
        if action_idx >= 8:
            action_type = "WALL"
            wall_idx = action_idx - 8
            is_horizontal = bool(wall_idx < 64)
            r = int((wall_idx % 64) // 8)
            c = int((wall_idx % 64) % 8)
            
            wall_info = {
                "orientation": "Horizontal" if is_horizontal else "Vertical",
                "row": r,
                "col": c
            }
            
            # 히트맵을 그리기 쉽도록 벽 데이터만 따로 누적
            self.match_data["wall_placements"].append({
                "player": player_type,
                "turn": self.current_turn,
                "orientation": wall_info["orientation"],
                "row": r,
                "col": c
            })

        # 2. 턴 정보 저장
        turn_record = {
            "turn": self.current_turn,
            "player": player_type,
            "action_idx": int(action_idx),
            "action_type": action_type,
            "wall_details": wall_info,
            "reward": float(reward),
            "is_done": is_done
        }
        
        self.match_data["turns"].append(turn_record)

    def save_log(self, file_prefix="match", directory="./data/replays"):
        """기록된 게임 데이터를 JSON 파일로 저장합니다."""
        os.makedirs(directory, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{file_prefix}_{timestamp}.json"
        filepath = os.path.join(directory, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.match_data, f, indent=4, ensure_ascii=False)
            
        return filepath