import heapq

class AStarAgent:
    def __init__(self, engine):
        self.engine = engine

    def get_shortest_path(self, start_pos, target_rows):
        """BFS를 사용하여 목표 행까지의 최단 경로를 구합니다."""
        queue = [(start_pos, [])]
        visited = {tuple(start_pos)}
        
        while queue:
            (r, c), path = queue.pop(0)
            
            # 목표 행에 도달했는지 확인
            if r in target_rows:
                return path
            
            # 상하좌우 이동 가능 여부 확인 (rule_engine의 로직 활용)
            for action in [0, 1, 2, 3]: # 상, 하, 좌, 우
                if self.engine.is_valid_move(action, is_agent_turn=True): # 현재 턴 상황 고려
                    # 임시 이동 후 좌표 계산
                    nr, nc = self._get_next_pos(r, c, action)
                    if (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append(((nr, nc), path + [action]))
        return []

    def _get_next_pos(self, r, c, action):
        # 액션에 따른 다음 좌표 계산 (rule_engine의 이동 로직과 동일해야 함)
        moves = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = moves[action]
        return r + dr, c + dc

    def predict(self, obs, deterministic=True):
        # 1. 현재 에이전트 위치와 목표 행 설정
        current_pos = self.engine.agent_pos # 또는 상대방이면 opponent_pos
        target_rows = [0] if current_pos[0] > 4 else [8] 
        
        # 2. 최단 경로 탐색
        path = self.get_shortest_path(current_pos, target_rows)
        
        # 3. 경로가 있다면 첫 번째 행동 반환, 없다면 랜덤 이동
        if path:
            return path[0], None
        else:
            return 0, None # 이동 불가 시 기본 액션