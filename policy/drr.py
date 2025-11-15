import copy
import random
import operator
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import MultivariateNormal, Categorical

from policy.policy import Policy

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

device = torch.device("cpu")
has_continuous_action_space = False

class K8sEnv:
    def __init__(self, cluster, args):
        self.cluster = cluster
        self.count = 0
        self.maxCount = args.maxcount
        self.action_space = args.action_space
        self.node_num = self.cluster.node_num
        self.job_num = 1
        self.node_feature = args.node_feature
        self.job_feature = args.job_feature
        self.observation_space = (self.node_num, self.node_feature)
        self.state = [[[0 for _ in range(self.observation_space[1])] for _ in range(self.observation_space[0])] for _ in range(1)]
        self.isDone = False
        self.epoch = -1
        self.reset()

    def reset(self):
        self.getState()
        self.isDone = False
        self.count = 0
        self.epoch += 1
        return np.array(self.state, dtype=np.float32)

    def getState(self):
        for idx, node in enumerate(self.cluster.node_list):
            res = []
            free_cpus = node.free_cpus
            free_cpus /= node.num_cpus * 100
            res.append(free_cpus)
            free_gpus = node.free_gpus
            free_gpus /= node.num_gpus * 100
            res.append(free_gpus)
            for k, free_gpus in node.node_gpu_res.items():
                free_gpus /= 100
                res.append(free_gpus)
            cpu_util = 1 - node.free_cpus / (node.num_cpus * 100)
            res.append(cpu_util)
            gpu_util = 1 - node.free_gpus / (node.num_gpus * 100)
            res.append(gpu_util)
            res.append(0)
            res.append(0)
            self.state[0][idx] = res

    def getReward(self, action):
        cpu_util = self.cluster.check_node_cpu_util()
        gpu_util = self.cluster.check_node_gpu_util()
        frag = self.cluster.check_node_frag()
        reward = (cpu_util + gpu_util) / 2 - frag
        return reward

    def action_mask(self, job):
        num_cpu, num_gpu = job["cpu_num"], job["gpu_num"]
        am = np.array([True]*self.action_space)
        for node in self.cluster.node_list:
            res = node.virtual_allocate_gpu(num_cpu, num_gpu, job)
            am[node.node_name] = res
        return am

    def step(self, action):
        self.count = self.count + 1
        self.getState()
        reward = self.getReward(action)
        if self.count >= self.maxCount:
            self.isDone = True
        return np.array(self.state, dtype=np.float32), reward, self.isDone

    def clone(self):
        return copy.deepcopy(self)


class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
        self.action_masks = []
        self.heuristic_actions = []
        self.is_heuristic_better = []
        self.frags = []
        self.frags_incre = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]
        del self.action_masks[:]
        del self.heuristic_actions[:]
        del self.is_heuristic_better[:]
        del self.frags[:]
        del self.frags_incre[:]


class ResourceAwareAttention(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.query = nn.Linear(feat_dim, feat_dim)
        self.key = nn.Linear(feat_dim, feat_dim)
        self.res_weight = nn.Sequential(
            nn.Linear(2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        resource_feats = x[..., :2]  # [batch_size, N, 2]
        resource_weights = 1 - self.res_weight(resource_feats).squeeze(-1)  # [batch_size, N]
        Q = self.query(x)  # [batch_size, N, feat_dim]
        K = self.key(x)  # [batch_size, N, feat_dim]
        attn_scores = torch.bmm(Q, K.transpose(1, 2))  # [batch_size, N, N]
        resource_mask = torch.diag_embed(resource_weights)  # [batch_size, N, N]
        hybrid_attn = attn_scores * resource_mask
        return torch.softmax(hybrid_attn, dim=-1)


class Actor_att(nn.Module):
    def __init__(self, n_states, n_actions, hidden_dim, init_dim):
        super(Actor_att, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(init_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )
        self.res_attn = ResourceAwareAttention(feat_dim=14)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden_dim, n_actions)

    def forward(self, x, action_mask=None):
        attn_weights = self.res_attn(x)
        x = torch.bmm(attn_weights, x)

        x = torch.unsqueeze(x, 1)
        x = self.conv1(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        x = self.dropout(x)
        x = self.head(x)
        if action_mask is not None:
            large_negative = -10e6 * torch.ones_like(x)
            x = torch.where(action_mask, x, large_negative)
        x = F.softmax(x, dim=-1)
        return x


class Actor(nn.Module):
    def __init__(self, n_states, n_actions, hidden_dim, init_dim):
        super(Actor, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(init_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden_dim, n_actions)

    def forward(self, x, action_mask=None):
        x = torch.unsqueeze(x, 1)
        x = self.conv1(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.dropout(x)
        x = self.head(x)
        if action_mask is not None:
            large_negative = -10e6 * torch.ones_like(x)
            x = torch.where(action_mask, x, large_negative)

        x = F.softmax(x, dim=-1)
        return x


class Critic(nn.Module):
    def __init__(self, n_states, n_actions, hidden_dim, init_dim):
        super(Critic, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(init_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.unsqueeze(x, 1)
        x = self.conv1(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.dropout(x)  # Dropout
        x = self.head(x)
        return x


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, has_continuous_action_space, action_std_init, args):
        super(ActorCritic, self).__init__()
        self.has_continuous_action_space = has_continuous_action_space
        if has_continuous_action_space:
            self.action_dim = action_dim
            self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)
        if has_continuous_action_space:
            self.actor = Actor(0, args.action_space, args.hidden_size, args.init_dim)
        else:
            if args.use_attn:
                self.actor = Actor_att(0, args.action_space, args.hidden_size, args.init_dim).to(device)
            else:
                self.actor = Actor(0, args.action_space, args.hidden_size, args.init_dim).to(device)
        self.critic = Critic(0, args.action_space, args.hidden_size, args.init_dim).to(device)

    def set_action_std(self, new_action_std):
        if self.has_continuous_action_space:
            self.action_var = torch.full((self.action_dim,), new_action_std * new_action_std).to(device)
        else:
            print("--------------------------------------------------------------------------------------------")
            print("WARNING : Calling ActorCritic::set_action_std() on discrete action space policy")
            print("--------------------------------------------------------------------------------------------")

    def forward(self):
        raise NotImplementedError

    def act(self, state, action_mask=None):
        if self.has_continuous_action_space:
            action_mean = self.actor(state)
            cov_mat = torch.diag(self.action_var).unsqueeze(dim=0)
            dist = MultivariateNormal(action_mean, cov_mat)
        else:
            action_probs = self.actor(state.to(device), action_mask)
            dist = Categorical(action_probs)

        action = dist.sample()
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state.to(device))

        return action.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state, action, action_mask=None):
        if self.has_continuous_action_space:
            action_mean = self.actor(state)
            action_var = self.action_var.expand_as(action_mean)
            cov_mat = torch.diag_embed(action_var).to(device)
            dist = MultivariateNormal(action_mean, cov_mat)

            if self.action_dim == 1:
                action = action.reshape(-1, self.action_dim)

        else:
            action_probs = self.actor(state.to(device), action_mask)
            dist = Categorical(action_probs)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state.to(device))

        return action_logprobs, state_values, dist_entropy


class Agent(object):
    def __init__(self, state_dim, action_dim, args):
        self.args = args
        self.lr_actor = args.lr_actor
        self.lr_critic = args.lr_critic
        self.has_continuous_action_space = has_continuous_action_space
        if has_continuous_action_space:
            self.action_std = args.action_std_init

        self.gamma = args.gamma
        self.eps_clip = args.eps_clip
        self.K_epochs = args.k_epochs

        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim, has_continuous_action_space, args.action_std_init, args).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': args.lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': args.lr_critic}
        ])

        self.policy_old = ActorCritic(state_dim, action_dim, has_continuous_action_space, args.action_std_init, args).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()
        self.batch_size = args.batch_size
        self.nll_loss = nn.NLLLoss(reduction="none")
        self.imitation_loss_weight = args.imitation_loss_weight

    def optimizer_reset(self):
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': self.lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': self.lr_critic}
        ])

    def set_action_std(self, new_action_std):

        if self.has_continuous_action_space:
            self.action_std = new_action_std
            self.policy.set_action_std(new_action_std)
            self.policy_old.set_action_std(new_action_std)

        else:
            print("--------------------------------------------------------------------------------------------")
            print("WARNING : Calling PPO::set_action_std() on discrete action space policy")
            print("--------------------------------------------------------------------------------------------")

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        print("--------------------------------------------------------------------------------------------")

        if self.has_continuous_action_space:
            self.action_std = self.action_std - action_std_decay_rate
            self.action_std = round(self.action_std, 4)
            if (self.action_std <= min_action_std):
                self.action_std = min_action_std
                print("setting actor output action_std to min_action_std : ", self.action_std)
            else:
                print("setting actor output action_std to : ", self.action_std)
            self.set_action_std(self.action_std)

        else:
            print("WARNING : Calling PPO::decay_action_std() on discrete action space policy")

        print("--------------------------------------------------------------------------------------------")

    def select_action(self, state, action_mask=None):

        if self.has_continuous_action_space:
            with torch.no_grad():
                state = torch.FloatTensor(state).to(device)
                action, action_logprob, state_val = self.policy_old.act(state)

            return action.detach().cpu().numpy().flatten()

        else:
            with torch.no_grad():
                state = torch.FloatTensor(state)
                action, action_logprob, state_val = self.policy_old.act(state, action_mask)

            return state, action, action_logprob, state_val, action_mask, [action.item()]

    def update(self, beta):
        if not self.args.use_dynamic_entropy:
            beta = 0.01
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # convert list to tensor
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(device)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(device)
        old_action_masks = torch.squeeze(torch.stack(self.buffer.action_masks, dim=0)).detach().to(device)

        is_heuristic_better = torch.tensor(self.buffer.is_heuristic_better, dtype=torch.bool).to(device)
        heuristic_actions = torch.tensor(self.buffer.heuristic_actions, dtype=torch.long).to(device)
        old_frags = torch.tensor(self.buffer.frags).detach().to(device)
        old_frags_incre = torch.tensor(self.buffer.frags_incre).detach().to(device)

        # calculate advantages
        advantages = rewards.detach() - old_state_values.detach() - self.args.use_advantage_adjustment * old_frags_incre.detach()

        loss_list = []

        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            loss_tmp = []
            ppo_loss_tmp = []
            value_loss_tmp = []
            entropy_loss_tmp = []
            imitation_loss_tmp = []
            for i in range(0, len(old_states), self.batch_size):
                old_state = old_states[i:i + self.batch_size]
                old_action = old_actions[i:i + self.batch_size]
                old_logprob = old_logprobs[i:i + self.batch_size]
                advantage = advantages[i:i + self.batch_size]
                reward = rewards[i:i + self.batch_size]
                old_action_mask = old_action_masks[i:i + self.batch_size]
                old_state_value = old_state_values[i:i + self.batch_size]

                # Evaluating old actions and values
                logprobs, state_values, dist_entropy = self.policy.evaluate(old_state, old_action, None)

                # match state_values tensor dimensions with rewards tensor
                state_values = torch.squeeze(state_values)

                # Finding the ratio (pi_theta / pi_theta__old)
                ratios = torch.exp(logprobs - old_logprob.detach())

                # Finding Surrogate Loss
                surr1 = ratios * advantage
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantage

                ppo_loss = -torch.min(surr1, surr2)

                value_loss = 0.5 * self.MseLoss(state_values, reward)

                entropy_loss = -beta * dist_entropy

                imitation_loss = torch.zeros_like(ppo_loss).to(device)
                # Compute imitation loss for better heuristic actions
                if is_heuristic_better.any():
                    indices = is_heuristic_better.nonzero(as_tuple=True)[0]

                    heuristic_action_probs = self.policy.actor(old_state[indices], old_action_mask[indices])
                    heuristic_actions_better = heuristic_actions[indices]

                    valid_indices = heuristic_actions_better != -1
                    heuristic_action_probs = heuristic_action_probs[valid_indices]
                    heuristic_actions_better = heuristic_actions_better[valid_indices]

                    if heuristic_actions_better.numel() > 0:
                        log_probs = torch.log(heuristic_action_probs + 1e-10)
                        heuristic_actions_better = heuristic_actions_better.long()
                        imitation_losses = self.nll_loss(log_probs, heuristic_actions_better)
                        imitation_loss[indices] = imitation_losses
                    else:
                        pass

                else:
                    pass

                # Total loss
                loss = (
                        ppo_loss
                        + value_loss
                        + entropy_loss
                        + self.imitation_loss_weight * imitation_loss
                )
                ppo_loss_tmp.append(ppo_loss.mean().item())
                value_loss_tmp.append(value_loss.mean().item())
                entropy_loss_tmp.append(entropy_loss.mean().item())
                imitation_loss_tmp.append((self.imitation_loss_weight * imitation_loss).mean().item())

                # take gradient step
                self.optimizer.zero_grad()
                loss = loss.mean()
                loss.backward()
                # torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

                loss_tmp.append(loss.item())

            loss_list.append(np.mean(loss_tmp))

        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # clear buffer
        self.buffer.clear()
        return np.mean(loss_list)

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))


class DRR(Policy):
    def __init__(self, trace, cluster, log_dir, logger, start_ts, args):
        super(DRR, self).__init__(trace, cluster, log_dir, logger, start_ts, args)
        self.name = "drr"
        self.env = K8sEnv(cluster, args)
        self.n_actions = self.env.action_space
        self.n_states = self.env.observation_space
        self.agent = Agent(self.n_states, self.n_actions, args)
        self.epoch = 0
        self.reward = []
        self.end = False
        self.beta = args.beta0
        self.call_im = 0

    # bestfit
    def consolidateSelect2(self, job):
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        self.avail_nodes = self.cluster.avail_node_list(job)
        if len(self.avail_nodes) < node_num:
            return False, [], -1
        scores = {}
        req_gpu = gpu_num
        max_gpus = self.cluster.total_gpus

        for node in self.avail_nodes:
            free_gpu = node.free_gpus
            sc = (free_gpu - req_gpu) / max_gpus
            scores[node.node_name] = (1.0 - sc) * 100

        scores = dict(sorted(scores.items(), key=operator.itemgetter(1), reverse=True))

        alloc_nodes = []
        nn = -1
        for node_name in scores:
            nn = node_name
            score = scores[node_name]
            if score == -1:
                return False, alloc_nodes, nn
            elif score >= 0:
                node = self.cluster.get_node(node_name)
                alloc_nodes.append((node, cpu_num, gpu_num))
                node_num -= 1

            if node_num == 0:
                break

        if node_num > 0:
            return False, alloc_nodes, nn

        return True, alloc_nodes, nn

    def consolidateSelect(self, job):
        node_num, cpu_num, gpu_num, duration = job["node_num"], job["cpu_num"], job["gpu_num"], job["duration"]
        self.env.getState()
        node_num2, cpu_num2, gpu_num2 = node_num / self.cluster.node_num, \
                                     cpu_num / (self.cluster.num_cpus_per_node * 100), \
                                     gpu_num / (self.cluster.num_gpus_per_node * 100)
        state = self.env.state
        for i in range(self.env.observation_space[0]):
            res = state[0][i]
            res[-2] = cpu_num2
            res[-1] = gpu_num2
            state[0][i] = res

        state = np.array(state, dtype=np.float32)
        state, action_tensor, action_logprob, state_val, action_mask, top_k_actions = self.agent.select_action(state, torch.tensor(self.env.action_mask(job)).to(device))

        alloc_nodes = []
        for node_name in top_k_actions:
            node = self.cluster.get_node(node_name)
            alloc_nodes.append((node, cpu_num, gpu_num))
            node_num -= 1
            if node_num == 0:
                break

        if node_num > 0:
            return False, alloc_nodes, state, action_tensor, action_logprob, state_val, action_mask, action_tensor.item()

        return True, alloc_nodes, state, action_tensor, action_logprob, state_val, action_mask, action_tensor.item()

    def place(self, job):
        is_heuristic_better = False
        select_flag, alloc_nodes, state, action_tensor, action_logprob, state_val, action_mask, action = self.consolidateSelect(job)
        select_flag2, alloc_nodes2, heuristic_action = self.consolidateSelect2(job)

        frag_before = self.cluster.check_node_frag()

        ppo_reward = self.virtual_bind(select_flag, alloc_nodes, job, self.cluster)

        heuristic_reward = self.virtual_bind(select_flag2, alloc_nodes2, job, self.cluster)
        if ppo_reward >= heuristic_reward or not self.args.use_imitation:
            res = self.bind(select_flag, alloc_nodes, job)
            if res:
                frag = self.cluster.check_node_frag()
                heuristic_action = -1
                self.agent.buffer.heuristic_actions.append(heuristic_action)
                self.agent.buffer.is_heuristic_better.append(is_heuristic_better)

                state_, reward, done = self.env.step(action)
                self.agent.buffer.rewards.append(reward)
                self.agent.buffer.is_terminals.append(done)

                self.agent.buffer.states.append(state)
                self.agent.buffer.actions.append(action_tensor)
                self.agent.buffer.logprobs.append(action_logprob)
                self.agent.buffer.state_values.append(state_val)
                self.agent.buffer.action_masks.append(action_mask)
                self.agent.buffer.frags.append(frag)
                if frag - frag_before <= 0:
                    de = 0
                else:
                    de = frag - frag_before
                self.agent.buffer.frags_incre.append(de)

                self.reward.append(reward)

                if done:
                    reward_mean = np.mean(self.reward)
                    if reward_mean < 0:
                        reward_mean = 0
                    self.beta = self.args.beta0 + (self.args.beta1 - self.args.beta0) * (reward_mean / 1) ** 2
                    loss = self.agent.update(self.beta)
                    self.env.reset()
                    self.logger.info(
                        f"Epoch: {self.epoch} | Reward_Mean: {np.mean(self.reward)} ｜ Reward_Sum: {np.sum(self.reward)} | Loss: {loss}")
                    self.epoch += 1
                    self.reward = []
                    self.call_im = 0

            return res

        # Store data in PPO buffer
        res = self.bind(select_flag2, alloc_nodes2, job)
        if res:
            self.call_im += 1
            frag = self.cluster.check_node_frag()
            is_heuristic_better = True
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(device)
                heuristic_action_tensor = torch.tensor([heuristic_action]).to(device)
                heuristic_action_logprob, state_value, _ = self.agent.policy_old.evaluate(
                    state_tensor, heuristic_action_tensor[0], None
                )
                heuristic_action_logprob = heuristic_action_logprob.detach()
                state_value = state_value.detach()
            self.agent.buffer.heuristic_actions.append(heuristic_action)
            self.agent.buffer.is_heuristic_better.append(is_heuristic_better)

            state_, reward, done = self.env.step(heuristic_action)
            self.agent.buffer.rewards.append(reward)
            self.agent.buffer.is_terminals.append(done)

            self.agent.buffer.states.append(state)
            self.agent.buffer.actions.append(heuristic_action_tensor)
            self.agent.buffer.logprobs.append(heuristic_action_logprob)
            self.agent.buffer.state_values.append(state_value)
            self.agent.buffer.action_masks.append(action_mask)
            self.agent.buffer.frags.append(frag)
            if frag - frag_before <= 0:
                de = 0
            else:
                de = frag - frag_before
            self.agent.buffer.frags_incre.append(de)

            self.reward.append(reward)

            if done:
                reward_mean = np.mean(self.reward)
                if reward_mean < 0:
                    reward_mean = 0
                self.beta = self.args.beta0 + (self.args.beta1 - self.args.beta0) * (reward_mean / 1) ** 2
                loss = self.agent.update(self.beta)
                self.env.reset()
                self.logger.info(
                    f"Epoch: {self.epoch} | Reward_Mean: {np.mean(self.reward)} ｜ Reward_Sum: {np.sum(self.reward)} | Loss: {loss}")
                self.epoch += 1
                self.reward = []
                self.call_im = 0

        return res


    def bind(self, select_flag, alloc_nodes, job):
        res = False
        """ Bind """
        if select_flag:
            gang_schedule = True
            for (node, req_cpu, req_gpu) in alloc_nodes:
                res = node.virtual_allocate_gpu(req_cpu, req_gpu, job)
                if not res:
                    gang_schedule = False
                    break

            if gang_schedule:
                for (node, req_cpu, req_gpu) in alloc_nodes:
                    allocate_gpus = node.allocate_gpu(req_cpu, req_gpu, job)
                    job["nodes"].append({node.node_name: allocate_gpus})
                res = True
            else:
                res = False
        else:
            res = False

        return res

    def virtual_bind(self, select_flag, alloc_nodes, job, cluster):
        res = False
        """ Bind """
        if select_flag:
            gang_schedule = True
            for (node, req_cpu, req_gpu) in alloc_nodes:
                res = node.virtual_allocate_gpu(req_cpu, req_gpu, job)
                if not res:
                    gang_schedule = False
                    break

            if gang_schedule:
                node_tmp = None
                allocate_gpus_tmp = []
                for (node, req_cpu, req_gpu) in alloc_nodes:
                    allocate_gpus = node.allocate_gpu(req_cpu, req_gpu, job)
                    allocate_gpus_tmp = allocate_gpus
                    node_tmp = node
                res = True
                cpu_util = cluster.check_node_cpu_util()
                gpu_util = cluster.check_node_gpu_util()
                frag = cluster.check_node_frag()
                reward = (cpu_util + gpu_util) / 2 - frag
                node_tmp.release_gpu(allocate_gpus_tmp, job)
                return reward
            else:
                res = False
                if not res:
                    return -1000000
        else:
            res = False
            if not res:
                return -1000000

    def classify_nodes(self, node_list, server_nums):
        source_nodes, target_nodes, utils, utils2 = [], [], [], []
        idle_nodes = []
        for node in node_list:
            util = 1 - node.free_gpus / (node.num_gpus*100)
            if util <= self.args.util_threshold:
                source_nodes.append(node)
                utils.append(util)
            else:
                target_nodes.append(node)
                utils2.append(util)
        self.logger.info(f"source_nodes: {len(source_nodes)}")
        length = len(source_nodes)
        if length < server_nums and length != 0:
            server_nums = length + min(server_nums - length, 2)
            sorted_pairs = sorted(zip(utils2, target_nodes), key=lambda x: (x[0], x[1].gpu_job_num))
            sorted_utils, sorted_target_nodes = zip(*sorted_pairs)
            utils2 = list(sorted_utils)
            target_nodes = list(sorted_target_nodes)

            source_nodes.extend(target_nodes[:server_nums - length])
            utils.extend(utils2[:server_nums - length])

            target_nodes = target_nodes[server_nums - length:]
        self.logger.info(f"idle_nodes: {len(idle_nodes)}")
        return source_nodes, target_nodes, utils, idle_nodes


    def simulate(self):
        prev_index = 0
        while self.end_job_num != self.total_job_num:
            new_job_num = 0

            """1. Check & Release End Jobs"""
            run_ls = self.run_list.copy()  # Avoid list.remove() issue
            for job in run_ls:
                if job["remain"] <= 0:
                    job["status"] = "end"
                    job["end_time"] = self.time
                    self.end_job_num += 1
                    if job["gpu_num"] > 0:
                        self.end_gpu_job_num += 1
                    if job["gpu_num"] >= 100 :
                        self.end_non_share_gpu_job_num += 1
                    self.cluster.release_resource(job)
                    self.run_list.remove(job)
                    self.moveRequest = True
                else:
                    job["remain"] -= job["rate"]

            """2. Check New Jobs"""
            # New Job
            for idx in range(prev_index, self.total_job_num):
                job = self.trace.job_list[idx]
                if job["toskip"]:
                    prev_index = idx + 1
                    self.end_job_num += 1
                    continue

                if job["submit_time"] == self.time:
                    self.submit_jobs += 1
                    job["status"] = "pend"
                    self.que_list.append(job)
                    prev_index = idx
                    new_job_num += 1
                elif job["submit_time"] > self.time:
                    break

            """Choose Reschedule Node"""
            if self.args.use_rescheduling and self.time % self.args.re_time == 0 and self.cluster.idle_node_num() == 0: # self.cluster.idle_node_num() / 1250 <= 0.75
                self.preempt_node_list = []
                preempt_list = set()
                node_list = self.cluster.busy_node_list()
                source_nodes, target_nodes, utils, idle_nodes = self.classify_nodes(node_list, 0)
                if len(source_nodes) != 0:
                    sorted_pairs = sorted(zip(utils, source_nodes), key=lambda x: (x[0], x[1].gpu_job_num))
                    sorted_utils, sorted_source_nodes = zip(*sorted_pairs)
                    source_nodes = list(sorted_source_nodes)
                    target_nodes_c = [copy.copy(node) for node in target_nodes]
                    for node in source_nodes:
                        for job, allocate_gpus in node.node_job_dict.items():
                            if job.__getitem__("gpu_num") == 0 or 0 < job.__getitem__("gpu_num") < 100 or (job["cpu_num"] < 1800 and job["gpu_num"] <= 100):
                                continue
                            need_cpu, need_gpu = job.__getitem__("cpu_num"), job.__getitem__("gpu_num")

                            scores = {}
                            for node_o in target_nodes_c:
                                scores[node_o] = -100
                                free_cpus, free_gpus = node_o.free_cpus, node_o.free_gpus
                                if not node_o.virtual_allocate_gpu(need_cpu, need_gpu, job):
                                    continue
                                sc1 = (free_cpus - need_cpu) / (node_o.num_cpus * 100)
                                sc2 = (free_gpus - need_gpu) / (node_o.num_gpus * 100)
                                sc = (1 - (sc1 + sc2)) * 100
                                scores[node_o] = sc
                            scores = dict(sorted(scores.items(), key=operator.itemgetter(1), reverse=True))
                            target_node = list(scores.keys())[0]
                            res = target_node.virtual_allocate_gpu(need_cpu, need_gpu, job)
                            if res:
                                if node not in self.preempt_node_list:
                                    self.preempt_node_list.append(node)
                                preempt_list.add(job)

                        if len(self.preempt_node_list) >= self.args.re_num:
                            break

                    """Preempt Job """
                    for job in preempt_list:
                        job["ckpt_times"] += 1
                        job.set_ckpt_time(self.time)
                        job["status"] = "pend"
                        job["overheadtime"] = self.time
                        assert self.cluster.release_resource(job) == True
                        job["nodes"] = []

                        if job not in self.overheadQ:
                            self.overheadQ.append(job)
                        if job in self.run_list:
                            self.run_list.remove(job)

                    nls = [node.node_name for node in self.preempt_node_list]
                    jls = [(job.__getitem__("cpu_num"), job.__getitem__("gpu_num")) for job in preempt_list]
                    if len(nls) != 0:
                        self.logger.info(f"Preemption: {nls, jls}")

            if self.time % 1 == 0:
                overheadQ = self.overheadQ.copy()
                for job in overheadQ:
                    if self.time - job["overheadtime"] >= 60:
                        job["overheadtime"] = 0
                        self.que_list.append(job)
                        self.overheadQ.remove(job)

            """3. Sort Job According to Priority"""
            if self.moveRequest:
                unschedulableQ = self.unschedulableQ.copy()
                for job in unschedulableQ:
                    if self.time - job["unschedulabletime"] >= job["backofftime"]:
                        self.que_list.append(job)
                        self.unschedulableQ.remove(job)
                    else:
                        self.backOffQ.append(job)
                        self.unschedulableQ.remove(job)

            if self.time % 1 == 0:
                backOffQ = self.backOffQ.copy()
                for job in backOffQ:
                    if self.time - job["unschedulabletime"] >= job["backofftime"]:
                        self.que_list.append(job)
                        self.backOffQ.remove(job)

            if self.time % 30 == 0:
                unschedulableQ = self.unschedulableQ.copy()
                for job in unschedulableQ:
                    if self.time - job["unschedulabletime"] >= 60:
                        self.que_list.append(job)
                        self.unschedulableQ.remove(job)

            self.que_list.sort(key=lambda x: x.__getitem__("submit_time"))

            """4. Allocate Job"""
            que_ls = self.que_list.copy()
            for job in que_ls:
                vis = self.place(job)
                if vis:
                    if job["ckpt_times"] == 0:
                        job["start_time"] = self.time
                        job["queue"] = self.time - job["submit_time"]
                    else:
                        job["queue"] = job["queue"] + (self.time - job.get_ckpt_time())
                    job["status"] = "run"
                    self.que_list.remove(job)
                    self.run_list.append(job)
                    self.moveRequest = False
                else:
                    self.unschedulableQ.append(job)
                    job["unschedulabletime"] = self.time
                    job["retry"] += 1
                    job["backofftime"] = min(2 ** job["retry"], 10)
                    self.que_list.remove(job)

            """5. Log & Result Recorder"""
            self.log_runtime()

            self.time += 1

        self.log_recorder(self.name)
