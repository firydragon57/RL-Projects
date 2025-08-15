import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random

class DQN(nn.Module):
    def __init__(self, in_shape, hidden, out_shape):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_shape, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_shape)
        )

    def forward(self, x) -> torch.Tensor:
        return self.layer(x)
    
class ReplayMemory:
    def __init__(self, maxlen):
        self.memory = deque([], maxlen)

    def append(self, transition):
        self.memory.append(transition)

    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)
    
    def __len__(self):
        return len(self.memory)
    
class CartPoleDQN:
    def __init__(self):
        # Environment
        self.env = gym.make("CartPole-v1", render_mode="human")
        self.num_inputs = self.env.observation_space.shape[0]
        self.num_actions = self.env.action_space.n

        # Hyper parameters
        self.alpha = 0.001 # Learning Rate
        self.gamma = 0.9 # Discount Rate
        self.network_sync_rate = 10 # Steps before syncing policy and target
        self.replay_memory_size = 1000
        self.mini_batch_size = 32
        self.epsilon = 1 # Used for epsilon greedy strategy
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        self.step_count = 0 # Used for determining how many steps were taken for syncing
        self.episodes = 800

        # Networks
        self.policy_dqn = DQN(in_shape=self.num_inputs, hidden=128, out_shape=self.num_actions)
        self.target_dqn = DQN(in_shape=self.num_inputs, hidden=128, out_shape=self.num_actions)

        self.target_dqn.load_state_dict(self.policy_dqn.state_dict())

        # Network Parameters
        self.loss_fn = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.policy_dqn.parameters(), lr=self.alpha)

        # Replay Memory
        self.memory = ReplayMemory(self.replay_memory_size)

        # Data Tracking for analysis
        self.reward_per_episode = []
        self.epsilon_history = []

    def train(self):
        for episode in range(self.episodes):
            state = self.env.reset()[0]
            terminated = False
            truncated = False
            episode_reward = 0

            while not terminated and not truncated:
                # Select epsilon greedy action
                if random.random() < self.epsilon:
                    action = self.env.action_space.sample()
                else:
                    action = self.policy_dqn(self.state_to_tensor(state)).argmax().item()

                # Execute the action
                new_state, reward, terminated, truncated, info = self.env.step(action)

                # Accumulate episode reward
                episode_reward += reward

                # Save experience into memory
                self.memory.append((state, action, new_state, reward, terminated))

                # Go to next state
                state = new_state

                # Increment step counter
                self.step_count += 1
            
            self.reward_per_episode.append(episode_reward)

            # Check if enough experience has been collected
            if len(self.memory) > self.mini_batch_size:
                mini_batch = self.memory.sample(self.mini_batch_size)
                self.optimize(mini_batch)

                # Decay the epsilon
                self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)
                self.epsilon_history.append(self.epsilon)

                # Copy policy network to target
                if self.step_count > self.network_sync_rate:
                    self.target_dqn.load_state_dict(self.policy_dqn.state_dict())
                    self.step_count = 0
            
            # Print progress
            if episode % 50 == 0 or episode == self.episodes - 1:
                avg_reward = np.mean(self.reward_per_episode[-100:]) if len(self.reward_per_episode) >= 100 else np.mean(self.reward_per_episode)
                print(f"Episode: {episode}, Average Reward (last 100): {avg_reward:.2f}, Epsilon: {self.epsilon:.4f}")

        # Save the policy
        torch.save(self.policy_dqn.state_dict(), "models/Cart_Pole_DQN.pt")

        # Create a new graph
        plt.figure(1)

        # Plot the average rewards (Y-axis) vs episodes (X-axis)
        sum_rewards = np.zeros(self.episodes)
        for x in range(self.episodes):
            sum_rewards[x] = np.sum(self.reward_per_episode[max(0, x - 100):(x+1)])
        plt.subplot(121)
        plt.plot(sum_rewards)

        # Plot the epsilon decay (Y-axis) vs episodes (X-axis)
        plt.subplot(122)
        plt.plot(self.epsilon_history)

        # Save plots
        plt.savefig('graphs/Cart_Pole_DQN.png')

    
    def state_to_tensor(self, state) -> torch.Tensor:
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        return state_tensor
    
    def optimize(self, mini_batch):
        current_q_list = []
        target_q_list = []

        for state, action, new_state, reward, terminated in mini_batch:
            if terminated:
                target = torch.Tensor([reward])
            else:
                target = torch.FloatTensor(
                    reward + self.gamma * self.target_dqn(self.state_to_tensor(new_state)).max()
                )

            # Get the current set of q values
            current_q = self.policy_dqn(self.state_to_tensor(state))
            current_q_list.append(current_q)

            # Get the target set of q values
            target_q = self.target_dqn(self.state_to_tensor(state))
            # Adjust the specific action to the target that was just calculated
            target_q[action] = target
            target_q_list.append(target_q)
        
        # Compute the loss
        loss = self.loss_fn(torch.stack(current_q_list), torch.stack(target_q_list))

        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def test(self, episodes):
        # Load learned model
        loaded_policy_dqn = DQN(self.num_inputs, 128, self.num_actions)
        loaded_policy_dqn.load_state_dict(torch.load("models/Cart_Pole_DQN.pt"))
        loaded_policy_dqn.eval()

        test_rewards = []

        for episode in range(episodes):
            state = self.env.reset()[0]
            terminated = False
            truncated = False
            episode_reward = 0

            while not terminated and not truncated:
                with torch.no_grad():
                    action = loaded_policy_dqn(self.state_to_tensor(state)).argmax().item()

                new_state, reward, terminated, truncated, _ = self.env.step(action)
                state = new_state
                episode_reward += reward

            test_rewards.append(episode_reward)
            print(f"Test Episode {episode}: Reward = {episode_reward}")
        
        self.env.close()

        # Print test summary
        print(f"\nTest Results Summary:")
        print(f"Average Reward: {np.mean(test_rewards):.2f}")
        print(f"Max Reward: {max(test_rewards)}")
        print(f"Min Reward: {min(test_rewards)}")
        print(f"Standard Deviation: {np.std(test_rewards):.2f}")



if __name__ == "__main__":
    env = CartPoleDQN()
    env.train()
    env.test(episodes=5)