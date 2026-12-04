"""Critic-only normalization interventions; upstream CrossQ update stays intact."""
import torch
from torch import nn
from sb3_contrib.crossq.policies import CrossQPolicy, CrossQCritic
from sb3_contrib.common.torch_layers import BatchRenorm1d


class AblationCritic(CrossQCritic):
    def __init__(self, *args, norm="brn", **kwargs):
        eps = kwargs.get("batch_norm_eps", 0.001)
        momentum = kwargs.get("batch_norm_momentum", 0.01)
        super().__init__(*args, **kwargs)
        self.norm = norm
        self.collect_stats = False
        if norm not in {"brn", "joint_bn", "separate_bn", "layer"}:
            raise ValueError(norm)
        if norm != "brn":
            for net in self.q_networks:
                for i, layer in enumerate(net):
                    if isinstance(layer, BatchRenorm1d):
                        size = layer.num_features
                        net[i] = (nn.LayerNorm(size, eps=eps) if norm == "layer"
                                  else nn.BatchNorm1d(size, eps=eps,
                                      momentum=1 - (1-momentum) ** 0.5 if norm == "separate_bn" else momentum))

    def set_bn_training_mode(self, mode):
        self.collect_stats = mode
        for layer in self.modules():
            if isinstance(layer, (BatchRenorm1d, nn.BatchNorm1d)):
                layer.train(mode)

    def forward(self, obs, actions):
        if self.norm == "separate_bn" and self.collect_stats:
            if obs.shape[0] % 2:
                raise ValueError("CrossQ joint critic input must contain two equal batches")
            s, ns = obs.chunk(2)
            a, na = actions.chunk(2)
            first, second = super().forward(s, a), super().forward(ns, na)
            return tuple(torch.cat([q, nq]) for q, nq in zip(first, second))
        return super().forward(obs, actions)


class AblationPolicy(CrossQPolicy):
    def __init__(self, *args, critic_norm="brn", **kwargs):
        self.critic_norm = critic_norm
        super().__init__(*args, **kwargs)

    def make_critic(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return AblationCritic(**kwargs, norm=self.critic_norm).to(self.device)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "critic_norm": self.critic_norm}
