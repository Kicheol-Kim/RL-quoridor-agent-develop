import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .rule_engine import QuoridorRuleEngine


class QuoridorEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, opponent_model=None):
        super().__init__()
        self.engine = QuoridorRuleEngine()
        self.opponent_model = opponent_model # 상대방 에이전트 모델(DQN, PPO 등) 전달 가능
        
        # 2. Action Space (중간보고서 기준 132 or 136차원 이산 행동)
        self.action_space = spaces.Discrete(132)
        
        # 3. Observation Space (중간보고서 기준 140차원 고정 벡터)
        # 신경망이 학습하기 좋도록 0~1 사이의 값으로 정규화된 Box 사용
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(140,), dtype=np.float32)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.engine.reset()
        self.current_step = 0 
        
        # ⭐️ [추가] 50% 확률로 상대방(Opponent)이 먼저 시작하도록 설정 (공수 교대)
        if np.random.rand() < 0.5:
            if self.opponent_model is not None:
                opp_obs = self._get_opponent_observation()
                valid_masks = self._get_opponent_action_masks()
                opp_action, _ = self.opponent_model.predict(opp_obs, action_masks=valid_masks, deterministic=True)
            else:
                valid_masks = self._get_opponent_action_masks()
                valid_idx = np.where(valid_masks == True)[0]
                opp_action = np.random.choice(valid_idx) if len(valid_idx) > 0 else None
                
            if opp_action is not None:
                self.engine.apply_action(opp_action, is_agent_turn=False)
                
        return self._get_obs(), {}

    def action_masks(self):
        """
        MaskablePPO에서 매 턴마다 호출하는 핵심 함수!
        선택 가능한 행동은 True(1), 불가능한 행동은 False(0)로 반환합니다.
        """
        mask = np.zeros(self.action_space.n, dtype=bool)
        for i in range(self.action_space.n):
            # 엔진의 통합 검증 함수 하나만 호출하면 됩니다.
            mask[i] = self.engine.is_valid_action(i, is_agent_turn=True)
        return mask

    def _get_obs(self):
        """
        현재 룰 엔진의 2D/객체 상태를 140차원의 1D Numpy 배열로 변환합니다.
        신경망의 빠른 학습(Gradient Descent)을 위해 모든 값은 0.0 ~ 1.0 사이로 정규화(Normalize)합니다.
        """
        # 1. 140차원 0 벡터 생성 (자료형은 신경망이 쓰는 float32)
        obs = np.zeros(140, dtype=np.float32)
        
        # 2. 벽 정보 (True/False boolean 배열을 0.0과 1.0으로 변환 후 1차원으로 폄)
        # engine.h_walls와 v_walls는 (8, 8) 크기의 numpy 배열이라고 가정
        obs[0:64] = self.engine.h_walls.flatten().astype(np.float32)
        obs[64:128] = self.engine.v_walls.flatten().astype(np.float32)
        
        # 3. 에이전트 위치 정규화 (8x8 인덱스 기준 최대값 8로 나눔)
        # 예: 좌표가 (4, 4)라면 -> (0.5, 0.5)로 변환
        obs[128] = self.engine.agent_pos[0] / 8.0
        obs[129] = self.engine.agent_pos[1] / 8.0
        
        obs[130] = self.engine.opponent_pos[0] / 8.0
        obs[131] = self.engine.opponent_pos[1] / 8.0
        
        # 4. 남은 벽 개수 정규화 (최대 10개 기준)
        obs[132] = self.engine.agent_walls_left / 10.0
        obs[133] = self.engine.opponent_walls_left / 10.0
        
        # 5. 확장 정보 (인덱스 134~139)
        # 4인용 확장이나, 에이전트의 목표 지점(Goal Row)을 알려주기 위해 사용 가능
        # 현재는 2인용 대전이므로 목표 행이 8(또는 0)임을 알려주는 플래그로 활용 가능
        obs[134] = 1.0 if self.engine.my_goal_row == 8 else 0.0
        
        return obs
    
    def _get_opponent_action_masks(self):
        """상대방 턴에서 가능한 행동(마스크)을 반환합니다."""
        mask = np.zeros(self.action_space.n, dtype=bool)
        for i in range(self.action_space.n):
            mask[i] = self.engine.is_valid_action(i, is_agent_turn=False)
        return mask

    def _get_opponent_observation(self):
        """
        상대방 모델이 올바른 판단을 하도록, 상태 관측값(obs)의 주객을 전도합니다.
        (내 위치 <-> 상대 위치, 내 벽 개수 <-> 상대 벽 개수 스왑)
        """
        obs = self._get_obs()
        opp_obs = np.copy(obs)
        
        # 1. 위치 정보 스왑 (128~129: 에이전트, 130~131: 상대)
        opp_obs[128:130] = obs[130:132]
        opp_obs[130:132] = obs[128:130]
        
        # 2. 남은 벽 개수 스왑 (132: 에이전트, 133: 상대)
        opp_obs[132] = obs[133]
        opp_obs[133] = obs[132]
        
        # 3. 목표 방향 플래그 반전 (134번 인덱스)
        opp_obs[134] = 1.0 - obs[134]
        
        return opp_obs
    
    def step(self, action):
        # 1. 불가능한 행동(반칙) 검증
        if not self.action_masks()[action]:
            return self._get_obs(), -100.0, True, False, {"error": "invalid_action"}

        # ⭐️ [수정] 직선거리가 아닌 'BFS 최단경로 길이'를 계산하여 이전 상태 저장
        # (rule_engine.py에 최단경로를 구하는 함수가 있다고 가정합니다. 없으면 아래 팁 참고!)
        old_path_len = self.engine.get_shortest_path_length(is_agent=True)
        
        # 2. 내 에이전트 행동 적용
        self.engine.apply_action(action, is_agent_turn=True)
        
        # ⭐️ [수정] 행동 이후의 'BFS 최단경로 길이' 계산
        new_path_len = self.engine.get_shortest_path_length(is_agent=True)
        
        # ----------------------------------------------------
        # ⭐️ 3. 새로운 보상(Reward) 시스템 적용
        # ----------------------------------------------------
        reward = -0.25  # 기본 턴 소모 페널티 (모든 행동에 대해 감점)
        
        if action < 8: # 이동 행동일 경우
            if new_path_len < old_path_len: 
                reward += 2.0  # 정답 경로로 전진함
            elif new_path_len > old_path_len: 
                reward -= 2.0  # 정답 경로에서 멀어짐 (역주행)
        else: # 벽 설치 행동일 경우
            # (선택) 상대방의 최단 경로가 늘어났다면 추가 보상을 줄 수도 있습니다!
            pass 
            
        # 4. 내 에이전트 승리 확인 (경로 길이가 0이 됨)
        if new_path_len == 0:
            return self._get_obs(), 100.0, True, False, {"msg": "Agent Won"}
            
        # 5. 무승부(최대 턴 초과) 확인
        self.current_step += 1
        if self.current_step >= 200:
            return self._get_obs(), reward, False, True, {"msg": "Draw"}

        # ----------------------------------------------------
        # 6. 상대방(Opponent) 턴 진행
        # ----------------------------------------------------
        if self.opponent_model is not None:
            # 상대방 모델이 있을 경우: 모델의 예측값 사용
            opp_obs = self._get_opponent_observation()
            valid_masks = self._get_opponent_action_masks()
            opp_action, _ = self.opponent_model.predict(opp_obs, action_masks=valid_masks, deterministic=True)
        else:
            # 초기 세대(Random): 무작위 행동
            valid_masks = self._get_opponent_action_masks()
            valid_idx = np.where(valid_masks == True)[0]
            opp_action = np.random.choice(valid_idx) if len(valid_idx) > 0 else None
                
        # 상대방 행동 적용 및 승리(나의 패배) 확인
        if opp_action is not None:
            self.engine.apply_action(opp_action, is_agent_turn=False)
            opp_dist = abs(self.engine.opponent_pos[0] - self.engine.opponent_goal_row)
            if opp_dist == 0:
                return self._get_obs(), -100.0, True, False, {"msg": "Opponent Won"}

        # 내 턴이 돌아왔으므로 새로운 상태 반환
        return self._get_obs(), reward, False, False, {}

    def _get_random_opponent_action(self):
        """
        Day 4~7의 교차 평가를 위한 '무작위로 움직이는 바보(Random Agent)' 로직입니다.
        상대방 시점에서의 Valid Action 중 하나를 무작위로 선택합니다.
        """
        # (실제 구현 시에는 상대방 기준의 action_mask를 구해서 np.random.choice로 뽑습니다)
        valid_actions = [i for i in range(self.action_space.n) if self.engine.is_valid_action(i, is_agent_turn=False)]
        if not valid_actions:
            return None
        return np.random.choice(valid_actions)
        
    def is_valid_move(self, action_idx, is_agent_turn=True):
        """
        주어진 방향(action_idx)으로의 이동이 쿼리도 룰에 어긋나지 않는지 검증합니다.
        """
        # 행동 공간 인덱스 매핑 (0~7)
        # 0: 상, 1: 하, 2: 좌, 3: 우
        # 4: 좌상, 5: 우상, 6: 좌하, 7: 우하
        r, c = self.agent_pos if is_agent_turn else self.opponent_pos
        opp_r, opp_c = self.opponent_pos if is_agent_turn else self.agent_pos

        # 1. 기본 4방향 이동 (0~3)
        if action_idx == 0:   # 상 (Up)
            # 벽에 막혀있는지 확인
            if not self._can_move_step(r, c, -1, 0): return False
            # 상대방이 내 바로 위에 있는 경우 (점프가 가능한지 확인)
            if r - 1 == opp_r and c == opp_c:
                # 점프 착지 지점이 보드 밖이거나 벽에 막혀있으면 직진 점프 불가
                if not self._can_move_step(opp_r, opp_c, -1, 0): return False
            return True

        elif action_idx == 1: # 하 (Down)
            if not self._can_move_step(r, c, 1, 0): return False
            if r + 1 == opp_r and c == opp_c:
                if not self._can_move_step(opp_r, opp_c, 1, 0): return False
            return True

        elif action_idx == 2: # 좌 (Left)
            if not self._can_move_step(r, c, 0, -1): return False
            if r == opp_r and c - 1 == opp_c:
                if not self._can_move_step(opp_r, opp_c, 0, -1): return False
            return True

        elif action_idx == 3: # 우 (Right)
            if not self._can_move_step(r, c, 0, 1): return False
            if r == opp_r and c + 1 == opp_c:
                if not self._can_move_step(opp_r, opp_c, 0, 1): return False
            return True

        # 2. 대각선 이동 (4~7) : 특정 조건(상대방이 가로막고 있고 그 뒤에 벽이 있음)에서만 활성화됨
        elif action_idx == 4: # 좌상 (Up-Left)
            # 조건 1: 상대가 위에 있고, 그 뒤가 벽으로 막혀서 직진 점프가 안 될 때, 왼쪽으로 빠짐
            condition_1 = (r - 1 == opp_r and c == opp_c) and self._can_move_step(r, c, -1, 0) and not self._can_move_step(opp_r, opp_c, -1, 0) and self._can_move_step(opp_r, opp_c, 0, -1)
            # 조건 2: 상대가 왼쪽에 있고, 그 뒤가 벽으로 막혀서 직진 점프가 안 될 때, 위쪽으로 빠짐
            condition_2 = (r == opp_r and c - 1 == opp_c) and self._can_move_step(r, c, 0, -1) and not self._can_move_step(opp_r, opp_c, 0, -1) and self._can_move_step(opp_r, opp_c, -1, 0)
            return condition_1 or condition_2

        # (5:우상, 6:좌하, 7:우하 도 같은 논리 구조로 작성됨 - 코드 길이상 생략하지만 패턴은 동일합니다)
        elif action_idx in [5, 6, 7]:
            # 동일한 조건문으로 상대방 위치 및 벽 확인 로직 구현
            return False # (임시)
            
        return False

    def apply_action(self, action_idx, is_agent_turn=True):
        """
        검증이 완료된 행동(Action)을 실제 보드판에 반영합니다.
        """
        # 이동 행동 (0~7)
        if action_idx < 8:
            r, c = self.agent_pos if is_agent_turn else self.opponent_pos
            opp_r, opp_c = self.opponent_pos if is_agent_turn else self.agent_pos
            new_r, new_c = r, c

            if action_idx == 0: # 상
                new_r -= 1
                if new_r == opp_r and new_c == opp_c: new_r -= 1 # 점프
            elif action_idx == 1: # 하
                new_r += 1
                if new_r == opp_r and new_c == opp_c: new_r += 1
            elif action_idx == 2: # 좌
                new_c -= 1
                if new_r == opp_r and new_c == opp_c: new_c -= 1
            elif action_idx == 3: # 우
                new_c += 1
                if new_r == opp_r and new_c == opp_c: new_c += 1
            elif action_idx == 4: # 좌상
                new_r -= 1; new_c -= 1
            elif action_idx == 5: # 우상
                new_r -= 1; new_c += 1
            elif action_idx == 6: # 좌하
                new_r += 1; new_c -= 1
            elif action_idx == 7: # 우하
                new_r += 1; new_c += 1

            # 좌표 업데이트
            if is_agent_turn:
                self.agent_pos = [new_r, new_c]
            else:
                self.opponent_pos = [new_r, new_c]

        # 벽 설치 행동 (8~135)
        else:
            wall_idx = action_idx - 8
            is_horizontal = (wall_idx < 64)
            r = (wall_idx % 64) // 8
            c = (wall_idx % 64) % 8

            if is_horizontal:
                self.h_walls[r, c] = True
            else:
                self.v_walls[r, c] = True

            # 남은 벽 개수 차감
            if is_agent_turn: self.agent_walls_left -= 1
            else: self.opponent_walls_left -= 1
    

    def _calculate_reward(self):
        # 보상 계산 로직
        pass