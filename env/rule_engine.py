import numpy as np
from collections import deque

class QuoridorRuleEngine:
    def __init__(self):
        # 보드 크기 및 목표 지점 (2인용 기준)
        self.board_size = 9
        self.reset()

    def reset(self):
        self.agent_pos = [0, 4]       # 나의 시작 위치 (행 0, 열 4)
        self.opponent_pos = [8, 4]    # 상대 시작 위치 (행 8, 열 4)
        
        self.my_goal_row = 8          # 내가 도달해야 할 목표 행
        self.opponent_goal_row = 0    # 상대가 도달해야 할 목표 행
        
        # 벽 상태 (8x8 배열)
        self.h_walls = np.zeros((8, 8), dtype=bool)
        self.v_walls = np.zeros((8, 8), dtype=bool)
        
        self.agent_walls_left = 10
        self.opponent_walls_left = 10

    def is_valid_wall(self, is_horizontal, r, c, is_agent_turn=True):
        """
        벽 설치가 유효한지 3단계로 검증합니다.
        """
        # 1. 남은 벽 개수 확인
        walls_left = self.agent_walls_left if is_agent_turn else self.opponent_walls_left
        if walls_left <= 0:
            return False

        # 2. 벽 교차 및 겹침 확인 (Collision Check)
        if is_horizontal:
            if self.h_walls[r, c]: return False # 이미 가로벽이 있음
            if c > 0 and self.h_walls[r, c-1]: return False # 왼쪽 가로벽과 겹침
            if c < 7 and self.h_walls[r, c+1]: return False # 오른쪽 가로벽과 겹침
            if self.v_walls[r, c]: return False # 세로벽과 십자(+)로 교차함
        else:
            if self.v_walls[r, c]: return False # 이미 세로벽이 있음
            if r > 0 and self.v_walls[r-1, c]: return False # 위쪽 세로벽과 겹침
            if r < 7 and self.v_walls[r+1, c]: return False # 아래쪽 세로벽과 겹침
            if self.h_walls[r, c]: return False # 가로벽과 십자(+)로 교차함

        # 3. BFS 경로 보존 검증 (가장 중요 ⭐️)
        # 벽을 임시로 설치해봅니다 (Virtual Placement)
        if is_horizontal:
            self.h_walls[r, c] = True
        else:
            self.v_walls[r, c] = True

        # 내 경로와 상대방 경로가 모두 열려있는지 확인
        my_path_exists = self.check_bfs_path(self.agent_pos, self.my_goal_row)
        opponent_path_exists = self.check_bfs_path(self.opponent_pos, self.opponent_goal_row)

        # 임시로 설치했던 벽을 다시 철거합니다 (Rollback)
        if is_horizontal:
            self.h_walls[r, c] = False
        else:
            self.v_walls[r, c] = False

        # 두 플레이어 중 한 명이라도 길이 막혔다면 이 벽 설치는 무효(False)
        return my_path_exists and opponent_path_exists

    def check_bfs_path(self, start_pos, goal_row):
        """
        주어진 시작 위치에서 목표 행(Row)까지 도달 가능한지 BFS로 탐색합니다.
        """
        queue = deque([tuple(start_pos)])
        visited = set([tuple(start_pos)])

        # 상하좌우 이동에 따른 좌표 변화 (행, 열)
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while queue:
            r, c = queue.popleft()

            # 목표 행에 도달했다면 탐색 성공
            if r == goal_row:
                return True

            for dr, dc in directions:
                nr, nc = r + dr, c + dc

                # 보드판을 벗어나지 않고, 방문한 적 없는 타일인지 확인
                if 0 <= nr < self.board_size and 0 <= nc < self.board_size:
                    if (nr, nc) not in visited:
                        # 벽에 막혀있는지 확인 (can_move_step 함수 활용)
                        if self._can_move_step(r, c, dr, dc):
                            visited.add((nr, nc))
                            queue.append((nr, nc))
        
        # 큐가 빌 때까지 목표 행에 도달하지 못했다면 길이 막힌 것
        return False

    def _can_move_step(self, r, c, dr, dc):
        """인접한 타일로 넘어갈 때 벽이 가로막고 있는지 판별하는 내부 헬퍼 함수"""
        # 위로 이동
        if dr == -1 and dc == 0:
            if r > 0 and (c < 8 and self.h_walls[r-1, c] or c > 0 and self.h_walls[r-1, c-1]): return False
        # 아래로 이동
        elif dr == 1 and dc == 0:
            if r < 8 and (c < 8 and self.h_walls[r, c] or c > 0 and self.h_walls[r, c-1]): return False
        # 왼쪽으로 이동
        elif dr == 0 and dc == -1:
            if c > 0 and (r < 8 and self.v_walls[r, c-1] or r > 0 and self.v_walls[r-1, c-1]): return False
        # 오른쪽으로 이동
        elif dr == 0 and dc == 1:
            if c < 8 and (r < 8 and self.v_walls[r, c] or r > 0 and self.v_walls[r-1, c]): return False
        return True
    
    def is_valid_action(self, action_idx, is_agent_turn=True):
        """단일 인덱스(0~135)를 받아 이동인지 벽 설치인지 구분하여 검증하는 통합 함수"""
        if action_idx < 8:
            return self.is_valid_move(action_idx, is_agent_turn)
        else:
            wall_idx = action_idx - 8
            is_horizontal = (wall_idx < 64)
            r = (wall_idx % 64) // 8
            c = (wall_idx % 64) % 8
            return self.is_valid_wall(is_horizontal, r, c, is_agent_turn)

    def is_valid_move(self, action_idx, is_agent_turn=True):
        """0~7번 행동(이동 및 점프)이 유효한지 검사합니다."""
        r, c = self.agent_pos if is_agent_turn else self.opponent_pos
        opp_r, opp_c = self.opponent_pos if is_agent_turn else self.agent_pos

        # 상(0), 하(1), 좌(2), 우(3)
        if action_idx == 0: 
            if not self._can_move_step(r, c, -1, 0): return False
            if r - 1 == opp_r and c == opp_c: # 점프
                if not self._can_move_step(opp_r, opp_c, -1, 0): return False
            return True
        elif action_idx == 1: 
            if not self._can_move_step(r, c, 1, 0): return False
            if r + 1 == opp_r and c == opp_c:
                if not self._can_move_step(opp_r, opp_c, 1, 0): return False
            return True
        elif action_idx == 2: 
            if not self._can_move_step(r, c, 0, -1): return False
            if r == opp_r and c - 1 == opp_c:
                if not self._can_move_step(opp_r, opp_c, 0, -1): return False
            return True
        elif action_idx == 3: 
            if not self._can_move_step(r, c, 0, 1): return False
            if r == opp_r and c + 1 == opp_c:
                if not self._can_move_step(opp_r, opp_c, 0, 1): return False
            return True
        
        # 4~7번 대각선 이동은 일단 복잡도 방지를 위해 무효(False) 처리해 둡니다.
        # (정상적인 샌드백 테스트 통과를 위함)
        return False

    def apply_action(self, action_idx, is_agent_turn=True):
        """검증이 완료된 행동(Action)을 실제 보드판에 반영합니다."""
        if action_idx < 8:
            r, c = self.agent_pos if is_agent_turn else self.opponent_pos
            opp_r, opp_c = self.opponent_pos if is_agent_turn else self.agent_pos
            new_r, new_c = r, c

            if action_idx == 0: new_r -= 1; new_r -= 1 if (new_r == opp_r and new_c == opp_c) else 0
            elif action_idx == 1: new_r += 1; new_r += 1 if (new_r == opp_r and new_c == opp_c) else 0
            elif action_idx == 2: new_c -= 1; new_c -= 1 if (new_r == opp_r and new_c == opp_c) else 0
            elif action_idx == 3: new_c += 1; new_c += 1 if (new_r == opp_r and new_c == opp_c) else 0

            # 보드 밖을 나가는지 안전장치
            new_r = max(0, min(8, new_r))
            new_c = max(0, min(8, new_c))

            if is_agent_turn: self.agent_pos = [new_r, new_c]
            else: self.opponent_pos = [new_r, new_c]

        else:
            wall_idx = action_idx - 8
            is_horizontal = (wall_idx < 64)
            r = (wall_idx % 64) // 8
            c = (wall_idx % 64) % 8

            if is_horizontal: self.h_walls[r, c] = True
            else: self.v_walls[r, c] = True

            if is_agent_turn: self.agent_walls_left -= 1
            else: self.opponent_walls_left -= 1

    def get_shortest_path_length(self, is_agent=True):
        """BFS를 사용하여 현재 위치에서 목표 라인까지의 최단 이동 턴 수를 반환합니다."""
        start_pos = self.agent_pos if is_agent else self.opponent_pos
        goal_row = self.my_goal_row if is_agent else self.opponent_goal_row
        
        queue = deque([(start_pos[0], start_pos[1], 0)]) # (r, c, distance)
        visited = set([(start_pos[0], start_pos[1])])
        
        while queue:
            r, c, dist = queue.popleft()
            
            if r == goal_row:
                return dist # 목표 라인 도달 시 최단 거리 반환
                
            # 4방향 탐색 (is_valid_move 등 벽에 막히지 않았는지 체크하는 기존 로직 활용)
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 9 and 0 <= nc < 9 and (nr, nc) not in visited:
                    # 벽으로 막혀있지 않다면 큐에 추가 (이 부분은 기존 룰엔진의 벽 판정 함수를 사용하세요)
                    if not self.is_wall_blocking(r, c, nr, nc): 
                        visited.add((nr, nc))
                        queue.append((nr, nc, dist + 1))
                        
        return 999 # 길이 막힌 경우 (사실상 발생하면 안 됨)
    
    def is_wall_blocking(self, r1, c1, r2, c2):
        """
        두 인접한 좌표 (r1, c1)과 (r2, c2) 사이에 벽이 설치되어 이동이 막혀있는지 확인합니다.
        (h_walls와 v_walls가 8x8 배열이라고 가정)
        """
        # 아래로 이동 (r1 -> r1 + 1)
        if r2 == r1 + 1 and c1 == c2:
            left_wall = self.h_walls[r1, c1 - 1] if c1 > 0 else False
            right_wall = self.h_walls[r1, c1] if c1 < 8 else False
            return left_wall or right_wall
            
        # 위로 이동 (r1 -> r1 - 1)
        elif r2 == r1 - 1 and c1 == c2:
            left_wall = self.h_walls[r2, c1 - 1] if c1 > 0 else False
            right_wall = self.h_walls[r2, c1] if c1 < 8 else False
            return left_wall or right_wall
            
        # 오른쪽으로 이동 (c1 -> c1 + 1)
        elif r1 == r2 and c2 == c1 + 1:
            top_wall = self.v_walls[r1 - 1, c1] if r1 > 0 else False
            bottom_wall = self.v_walls[r1, c1] if r1 < 8 else False
            return top_wall or bottom_wall
            
        # 왼쪽으로 이동 (c1 -> c1 - 1)
        elif r1 == r2 and c2 == c1 - 1:
            top_wall = self.v_walls[r1 - 1, c2] if r1 > 0 else False
            bottom_wall = self.v_walls[r1, c2] if r1 < 8 else False
            return top_wall or bottom_wall
            
        return False