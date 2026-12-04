"""Behavioral checks for interventions, serialization, and truncation."""
import copy
import numpy as np
import pytest
import torch
from sb3_contrib import CrossQ
from stable_baselines3.common.logger import configure
from train import build_model, Evaluation, rng_state, restore_rng


def config(norm="brn"):
    return dict(env="Pendulum-v1", algorithm="crossq", width=16, norm=norm,
                batch_size=8, learning_starts=8, utd=1, seed=3, steps=32,
                eval_freq=16, eval_episodes=1)


@pytest.mark.parametrize("norm", ["brn", "joint_bn", "separate_bn", "layer"])
def test_train_save_load(norm, tmp_path):
    torch.set_num_threads(1)
    model = build_model(config(norm), "cpu")
    model.learn(32)
    obs = model.get_env().reset()
    pred = model.predict(obs, deterministic=True)[0]
    model.save(tmp_path / norm)
    restored = CrossQ.load(tmp_path / norm, device="cpu")
    np.testing.assert_array_equal(pred, restored.predict(obs, deterministic=True)[0])
    assert restored.critic.norm == norm
    assert not hasattr(model, "critic_target")
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    model.get_env().close()


def test_separate_bn_splits_only_joint_update():
    model = build_model(config("separate_bn"), "cpu")
    seen = []
    hook = model.critic.q_networks[0].register_forward_pre_hook(lambda m, args: seen.append(len(args[0])))
    obs, actions = torch.randn(16, 3), torch.randn(16, 1)
    model.critic.set_bn_training_mode(True)
    result = model.critic(obs, actions)
    assert seen == [8, 8] and result[0].shape == (16, 1)
    seen.clear()
    model.critic.set_bn_training_mode(False)
    model.critic(obs, actions)
    assert seen == [16]
    hook.remove()
    model.get_env().close()


def test_brn_policy_matches_upstream():
    cfg = config()
    custom = build_model(cfg, "cpu")
    reference = CrossQ("MlpPolicy", cfg["env"], learning_rate=1e-3,
        policy_kwargs=dict(net_arch=dict(pi=[256,256], qf=[16,16])), seed=3,
        batch_size=8, learning_starts=8, buffer_size=1_000_000, policy_delay=3, device="cpu")
    assert custom.policy.state_dict().keys() == reference.policy.state_dict().keys()
    for key, value in custom.policy.state_dict().items():
        torch.testing.assert_close(value, reference.policy.state_dict()[key], rtol=0, atol=0)
    initial_rng = rng_state()
    custom.learn(32)
    restore_rng(initial_rng)
    reference.learn(32)
    for key, value in custom.policy.state_dict().items():
        torch.testing.assert_close(value, reference.policy.state_dict()[key], rtol=0, atol=0)
    custom.get_env().close(); reference.get_env().close()


def test_eval_preserves_rng_and_statistics(tmp_path):
    model = build_model(config("joint_bn"), "cpu")
    model.learn(24)
    callback = Evaluation(config("joint_bn"), tmp_path)
    callback.init_callback(model)
    callback.start = __import__("time").perf_counter()
    before = copy.deepcopy(model.policy.state_dict())
    state = rng_state()
    expected = torch.rand(5)
    restore_rng(state)
    callback.evaluate()
    torch.testing.assert_close(torch.rand(5), expected, rtol=0, atol=0)
    for k, v in before.items():
        torch.testing.assert_close(v, model.policy.state_dict()[k], rtol=0, atol=0)
    callback.env.close(); model.get_env().close()


def test_timeout_bootstraps():
    model = build_model(config(), "cpu")
    rb = model.replay_buffer
    obs = np.zeros((1,3), dtype=np.float32)
    rb.add(obs, obs, np.zeros((1,1)), np.ones(1), np.ones(1), [{"TimeLimit.truncated":True}])
    assert rb.sample(1).dones.item() == 0
    model.get_env().close()


def test_final_evaluation_matches_saved_update_count(tmp_path):
    model = build_model(config(), "cpu")
    callback = Evaluation(config(), tmp_path)
    model.learn(32, callback=callback)
    assert callback.rows[-1]["updates"] == model._n_updates == 24
    assert [r["step"] for r in callback.rows] == [0,16,32]
    model.get_env().close()
