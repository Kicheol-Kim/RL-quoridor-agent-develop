import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .rule_engine import QuoridorRuleEngine


class QuoridorEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, opponent_policy=None):
        super().__init__()
        self.engine = QuoridorRuleEngine()
        self.opponent_policy = opponent_policy # 상대방 에이전트 모델(DQN, PPO 등) 전달 가능
        
        # 2. Action Space (중간보고서 기준 132 or 136차원 이산 행동)
        self.action_space = spaces.Discrete(132)
        
        # 3. Observation Space (중간보고서 기준 140차원 고정 벡터)
        # 신경망이 학습하기 좋도록 0~1 사이의 값으로 정규화된 Box 사용
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(140,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.engine.reset()
        
        self.current_step = 0 
        
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        # 1. 내 행동 적용
        self.engine.apply_action(action, is_agent_turn=True)
        
        # 2. 상대방 행동 결정 (opponent_policy가 있으면 그 모델 사용, 없으면 랜덤)
        if self.opponent_policy is not None:
            # 상대 모델이 action을 예측하게 함
            obs = self._get_obs(is_agent_turn=False) 
            opponent_action, _ = self.opponent_policy.predict(obs, deterministic=True)
        else:
            opponent_action = self._get_random_opponent_action()
            
        self.engine.apply_action(opponent_action, is_agent_turn=False)
        
        return self._get_obs(), reward, terminated, truncated, {}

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
    
    def step(self, action):
        """
        에이전트가 행동을 취하면, 보상을 계산하고 상대방의 턴을 진행한 뒤 다음 상태를 반환합니다.
        """
        # 1. 불가능한 행동(반칙)에 대한 이중 안전장치
        # MaskablePPO를 쓰면 발생할 일이 없지만, 혹시 모를 버그에 대비해 강한 페널티를 줍니다.
        if not self.action_masks()[action]:
            # 반칙 시 즉시 에피소드 종료 및 -10 페널티 (논문 계획 참조)
            return self._get_obs(), -10.0, True, False, {"error": "invalid_action"}

        # 행동 적용 전, 목표 지점까지의 거리 측정 (보상 셰이핑용)
        old_dist = abs(self.engine.agent_pos[0] - self.engine.my_goal_row)

        # 2. 내 에이전트의 행동을 룰 엔진에 적용
        self.engine.apply_action(action, is_agent_turn=True)

        # 3. 보상 셰이핑 (Reward Shaping) 계산
        new_dist = abs(self.engine.agent_pos[0] - self.engine.my_goal_row)
        reward = 0.0
        
        if action < 8: # 이동 행동일 경우에만 전진/후진 보상 적용
            if new_dist < old_dist:
                reward = 2.0   # 전진 시 +2
            elif new_dist > old_dist:
                reward = -2.0  # 후퇴 시 -2
            else:
                reward = 0.0   # 좌우 이동은 0

        # 4. 내 에이전트 승리 조건 확인
        if new_dist == 0:
            return self._get_obs(), 100.0, True, False, {"msg": "Agent Won"}

        # ----------------------------------------------------
        # 5. 상대방(Random Agent)의 자동 턴 진행
        # ----------------------------------------------------
        opponent_action = self._get_random_opponent_action()
        if opponent_action is not None:
            self.engine.apply_action(opponent_action, is_agent_turn=False)

            # 상대방 승리 조건 확인 (내가 패배함)
            opp_dist = abs(self.engine.opponent_pos[0] - self.engine.opponent_goal_row)
            if opp_dist == 0:
                return self._get_obs(), -100.0, True, False, {"msg": "Opponent Won"}

        # 6. 무한 루프 방지 (최대 턴 수 도달 시 무승부 처리)
        self.current_step += 1
        truncated = False
        if self.current_step >= 200: # 예: 200턴이 넘어가면 강제 종료
            truncated = True

        # 다시 내 턴이 돌아온 상태의 140차원 벡터를 반환
        return self._get_obs(), reward, False, truncated, {}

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