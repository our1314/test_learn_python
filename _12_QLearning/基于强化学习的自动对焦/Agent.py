# ---------- 3. DQN 网络与智能体 ----------
class DQN(nn.Module):
    def __init__(self, input_channels=3, n_actions=5):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        # 根据输入尺寸 128x128 计算全连接层输入维度
        self.fc_input_dim = self._get_conv_out(input_channels)
        self.fc1 = nn.Linear(self.fc_input_dim, 512)
        self.fc2 = nn.Linear(512, n_actions)

    def _get_conv_out(self, channels):
        o = torch.zeros(1, channels, 128, 128)
        o = self.conv1(o)
        o = self.conv2(o)
        o = self.conv3(o)
        return int(np.prod(o.size()))

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# ---------- 经验回放 ----------
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*transitions))
        state = torch.stack(batch.state)
        action = torch.tensor(batch.action, dtype=torch.long).unsqueeze(1)
        reward = torch.tensor(batch.reward, dtype=torch.float32).unsqueeze(1)
        next_state = torch.stack(batch.next_state)
        done = torch.tensor(batch.done, dtype=torch.float32).unsqueeze(1)
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

# ---------- DQN 智能体 ----------
class DQNAgent:
    def __init__(self, n_actions=5, lr=1e-4, gamma=0.99, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=1000):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        self.policy_net = DQN(n_actions=n_actions)
        self.target_net = DQN(n_actions=n_actions)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(capacity=20000)
        self.batch_size = 32

    def select_action(self, state, training=True):
        self.steps_done += 1
        if training:
            self.epsilon = self.epsilon_end + (1.0 - self.epsilon_end) * \
                           np.exp(-1. * self.steps_done / self.epsilon_decay)
        else:
            self.epsilon = 0.0

        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            q_values = self.policy_net(state.unsqueeze(0))
            return q_values.argmax().item()

    def update(self):
        if len(self.memory) < self.batch_size:
            return
        state, action, reward, next_state, done = self.memory.sample(self.batch_size)
        q_values = self.policy_net(state).gather(1, action)
        next_q_values = self.target_net(next_state).max(1)[0].unsqueeze(1)
        expected_q = reward + self.gamma * next_q_values * (1 - done)
        loss = F.mse_loss(q_values, expected_q.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())