import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque, namedtuple
import cv2

# ---------- 1. 清晰度评价函数 ----------
def focus_measure(image):
    """拉普拉斯方差：值越大表示图像越清晰。image: (H,W,C) 或 (H,W)"""
    if image.ndim == 3:
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = image.astype(np.uint8)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# ---------- 2. 仿真对焦环境 ----------
class SimulatedAutofocusEnv:
    """
    仿真自动对焦环境。
    状态：当前对焦位置对应的模糊图像（归一化）。
    动作：0-粗正向, 1-细正向, 2-停止, 3-细负向, 4-粗负向。
    焦距范围 [0, 1]，真实清晰位置随机设定。
    """
    def __init__(self, image_size=128, focal_range=1.0, max_steps=30):
        self.image_size = image_size
        self.focal_range = focal_range
        self.max_steps = max_steps
        self.action_steps = {0: 0.1, 1: 0.02, 2: 0.0, 3: -0.02, 4: -0.1}  # 粗/细步长
        self.reset()

    def _generate_scene(self):
        """生成一张随机纹理场景图作为清晰图像源"""
        return np.random.randint(0, 256, (self.image_size, self.image_size, 3), dtype=np.uint8)

    def _apply_blur(self, image, focus_pos):
        """根据离焦程度应用高斯模糊。模糊核大小与 |focus_pos - true_focus| 成正比。"""
        distance = abs(focus_pos - self.true_focus) / self.focal_range
        # 最大模糊核15，最小1（清晰）
        ksize = max(1, int(15 * distance))
        if ksize % 2 == 0:
            ksize += 1
        if ksize <= 1:
            return image.copy()
        blurred = cv2.GaussianBlur(image, (ksize, ksize), sigmaX=ksize * 0.5)
        return blurred

    def _get_observation(self, focus_pos):
        img = self._apply_blur(self.scene_image, focus_pos)
        # 转为 (C,H,W) 并归一化到 [0,1]
        obs = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        return obs

    def _compute_reward(self, focus_pos, action, done):
        """奖励设计：向清晰位置移动给予正奖励，停止在对焦位置给予大奖励。"""
        distance = abs(focus_pos - self.true_focus) / self.focal_range
        # 基础奖励：距离越小奖励越高
        reward = -distance
        if done:
            if distance < 0.02:  # 成功停止在对焦位置
                reward += 10.0
            else:  # 未在对焦位置停止，惩罚
                reward -= 5.0
        # 额外奖励：鼓励减少距离的动作（塑形奖励）
        if action in [0, 1, 3, 4]:
            prev_distance = abs(self.prev_focus - self.true_focus) / self.focal_range
            if distance < prev_distance:
                reward += 0.5
        return reward

    def reset(self):
        self.scene_image = self._generate_scene()
        self.true_focus = np.random.uniform(0.1, 0.9)  # 随机清晰点
        self.focus_pos = np.random.uniform(0.0, 1.0)  # 随机初始位置
        self.prev_focus = self.focus_pos
        self.step_count = 0
        self.done = False
        return self._get_observation(self.focus_pos)

    def step(self, action):
        assert not self.done
        self.prev_focus = self.focus_pos
        delta = self.action_steps[action]
        self.focus_pos = np.clip(self.focus_pos + delta, 0.0, self.focal_range)
        self.step_count += 1

        done = False
        if action == 2:  # 停止动作
            done = True
        elif self.step_count >= self.max_steps:
            done = True
        elif abs(self.focus_pos - self.true_focus) < 0.005:  # 进入景深范围可提前结束
            # 但不强制结束，智能体可选择继续微调或停止
            pass

        reward = self._compute_reward(self.focus_pos, action, done)
        obs = self._get_observation(self.focus_pos)
        self.done = done
        return obs, reward, done, {}