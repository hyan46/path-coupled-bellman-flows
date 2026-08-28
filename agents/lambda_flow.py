from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, ValueVectorField

class LambdaFlowAgent(flax.struct.PyTreeNode):
    """Lambda-transform flow-matching agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        batch_size = batch["actions"].shape[0]
        rng, t_rng, eps_rng = jax.random.split(rng, 3)

        observations = batch["observations"]
        actions = batch["actions"]
        rewards = jnp.expand_dims(batch["rewards"], axis=-1)
        next_observations = batch["next_observations"]
        if "dones" in batch:
            dones = jnp.expand_dims(batch["dones"], axis=-1)
        elif "terminals" in batch:
            dones = jnp.expand_dims(batch["terminals"], axis=-1)
        elif "masks" in batch:
            dones = jnp.expand_dims(1.0 - batch["masks"], axis=-1)
        else:
            dones = jnp.zeros((batch_size, 1))
        terminal_current = batch.get("terminal_current", jnp.zeros((batch_size, 1)))

        t = jax.random.uniform(t_rng, (batch_size, 1))
        eps = jax.random.normal(eps_rng, (batch_size, 1))

        gamma = self.config["discount"]
        lam = self.config["lambda_param"]
        gamma_mask = gamma * (1.0 - dones)
        lambda_mask = lam * (1.0 - dones)

        # Successor action a' for the Bellman backup. Do NOT silently reuse the
        # current action (that was a real confound: it makes the backup use the
        # wrong continuation action). Require dataset-provided next_actions unless
        # legacy behavior is explicitly requested.
        if "next_actions" in batch:
            next_actions = batch["next_actions"]
        elif self.config["bootstrap_next_action"] == "current_action_legacy":
            next_actions = actions
        else:
            raise ValueError(
                "lambda_flow requires batch['next_actions'] for a correct multi-action "
                "Bellman backup. Enable dataset.return_next_actions (done in main.py for "
                "lambda_flow), or set agent.bootstrap_next_action='current_action_legacy' "
                "to reproduce the old current-action-as-next-action behavior."
            )

        # Compute the successor return endpoint X' from BOTH target critics and
        # aggregate (clipped-double-Q style, config["ret_agg"] == "min", for
        # maximization-bias reduction; "mean" is a plain ensemble). Previously
        # only target_critic_flow1 was used and only critic_flow1 was trained,
        # which left critic_flow2 at its random initialization while
        # sample_actions still scored candidate actions with q_agg over both
        # critics -- injecting a random critic into action selection and
        # discarding the double-Q pessimism the twin-critic design provides.
        # This mirrors the sibling sw_bellman / value_flows agents, which
        # aggregate both target critics in the target and train both critics.
        x_prime1 = self.compute_flow_returns(
            eps, next_observations, next_actions, flow_network_name="target_critic_flow1"
        )
        x_prime2 = self.compute_flow_returns(
            eps, next_observations, next_actions, flow_network_name="target_critic_flow2"
        )
        if self.config["ret_agg"] == "min":
            x_prime = jnp.minimum(x_prime1, x_prime2)
        elif self.config["ret_agg"] == "max":
            x_prime = jnp.maximum(x_prime1, x_prime2)
        elif self.config["ret_agg"] == "mean":
            x_prime = 0.5 * (x_prime1 + x_prime2)
        else:
            raise ValueError(f"Unknown ret_agg: {self.config['ret_agg']!r}")
        x_prime = jnp.where(dones, 0.0, x_prime)

        z_t_prime = t * x_prime + (1.0 - t) * eps
        z_t_terminal = (1.0 - t) * eps
        z_t_non_terminal = t * rewards + gamma_mask * z_t_prime + (1.0 - t) * (1.0 - gamma_mask) * eps
        z_t = jnp.where(terminal_current, z_t_terminal, z_t_non_terminal)

        # Target velocity aggregated over both target critics at the same query
        # point (matching the ret_agg used for the endpoint above).
        target_velocity1 = self.network.select("target_critic_flow1")(z_t_prime, t, next_observations, next_actions)
        target_velocity2 = self.network.select("target_critic_flow2")(z_t_prime, t, next_observations, next_actions)
        if self.config["ret_agg"] == "min":
            target_velocity = jnp.minimum(target_velocity1, target_velocity2)
        elif self.config["ret_agg"] == "max":
            target_velocity = jnp.maximum(target_velocity1, target_velocity2)
        elif self.config["ret_agg"] == "mean":
            target_velocity = 0.5 * (target_velocity1 + target_velocity2)
        else:
            raise ValueError(f"Unknown ret_agg: {self.config['ret_agg']!r}")
        target_velocity = jnp.where(dones, -eps, target_velocity)

        epsilon_term = (lam - 1.0) * eps - dones * lam * eps
        v_target = rewards + lambda_mask * target_velocity + (gamma_mask - lambda_mask) * x_prime + epsilon_term
        v_target = jnp.where(terminal_current, -eps, v_target)
        # Explicit gradient boundary: the target is a bootstrap built from the
        # target critics only and must never propagate gradients into the online
        # critics being trained (it doesn't today, since it uses target_params,
        # but make the intent explicit and robust to future refactors).
        v_target = jax.lax.stop_gradient(v_target)

        # Train BOTH critics on the shared target (the twin-critic ensemble the
        # network definition, target updates, and sample_actions already assume).
        v_pred1 = self.network.select("critic_flow1")(z_t, t, observations, actions, params=grad_params)
        v_pred2 = self.network.select("critic_flow2")(z_t, t, observations, actions, params=grad_params)
        critic_loss = ((v_pred1 - v_target) ** 2 + (v_pred2 - v_target) ** 2).mean()

        # Collapse-diagnosis instrumentation (jit-safe scalar reductions only).
        # Mirrors the signal set in sw_bellman/agents/swbf_homotopy.py so the
        # two harnesses can be compared column-for-column around the 500k-900k
        # collapse window.
        td_resid = v_pred1 - v_target
        critic_disagree = jnp.abs(v_pred1 - v_pred2)
        na_abs = jnp.abs(next_actions)
        info = {
            "critic_loss": critic_loss,
            "v_target/mean": v_target.mean(),
            "v_target/std": v_target.std(),
            "v_target/absmax": jnp.abs(v_target).max(),
            "v_target/min": v_target.min(),
            "v_target/max": v_target.max(),
            "v_pred/mean": v_pred1.mean(),
            "v_pred/absmax": jnp.abs(v_pred1).max(),
            "critic_disagree/mean": critic_disagree.mean(),
            "critic_disagree/max": critic_disagree.max(),
            "td_resid/absmean": jnp.abs(td_resid).mean(),
            "td_resid/absmax": jnp.abs(td_resid).max(),
            "x_prime/absmax": jnp.abs(x_prime).max(),
            "x_prime/mean": x_prime.mean(),
            "target_velocity/absmax": jnp.abs(target_velocity).max(),
            "next_action/abs_mean": na_abs.mean(),
            "next_action/frac_at_clip": (na_abs > 0.99).mean(),
            "reward/mean": rewards.mean(),
        }
        return critic_loss, info

    def actor_loss(self, batch, grad_params, rng):
        batch_size, action_dim = batch["actions"].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch["actions"]
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select("actor_flow")(
            batch["observations"], x_t, t, params=grad_params
        )
        actor_loss = jnp.mean((pred - vel) ** 2)
        return actor_loss, {"actor_loss": actor_loss}

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng
        rng, critic_rng, actor_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f"critic/{k}"] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f"actor/{k}"] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config["tau"] + tp * (1 - self.config["tau"]),
            self.network.params[f"modules_{module_name}"],
            self.network.params[f"modules_target_{module_name}"],
        )
        network.params[f"modules_target_{module_name}"] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, "critic_flow1")
        self.target_update(new_network, "critic_flow2")

        return self.replace(network=new_network, rng=new_rng), info

    @partial(jax.jit, static_argnames=("flow_network_name",))
    def compute_flow_returns(
        self,
        noises,
        observations,
        actions,
        init_times=None,
        end_times=None,
        flow_network_name="critic_flow",
    ):
        noisy_returns = noises
        if init_times is None:
            init_times = jnp.zeros((*noisy_returns.shape[:-1], 1), dtype=noisy_returns.dtype)
        if end_times is None:
            end_times = jnp.ones((*noisy_returns.shape[:-1], 1), dtype=noisy_returns.dtype)
        step_size = (end_times - init_times) / self.config["num_flow_steps"]

        def func(carry, i):
            (noisy_returns,) = carry
            times = i * step_size + init_times
            vector_field = self.network.select(flow_network_name)(
                noisy_returns, times, observations, actions
            )
            new_noisy_returns = noisy_returns + step_size * vector_field
            if self.config["clip_flow_returns"]:
                new_noisy_returns = jnp.clip(
                    new_noisy_returns,
                    self.config["min_reward"] / (1 - self.config["discount"]),
                    self.config["max_reward"] / (1 - self.config["discount"]),
                )
            return (new_noisy_returns,), None

        (noisy_returns,), _ = jax.lax.scan(
            func, (noisy_returns,), jnp.arange(self.config["num_flow_steps"])
        )
        return noisy_returns

    @jax.jit
    def compute_flow_actions(self, noises, observations, init_times=None, end_times=None):
        noisy_actions = noises
        if init_times is None:
            init_times = jnp.zeros((*noisy_actions.shape[:-1], 1), dtype=noisy_actions.dtype)
        if end_times is None:
            end_times = jnp.ones((*noisy_actions.shape[:-1], 1), dtype=noisy_actions.dtype)
        step_size = (end_times - init_times) / self.config["num_flow_steps"]

        def func(carry, i):
            (noisy_actions,) = carry
            times = i * step_size + init_times
            vector_field = self.network.select("actor_flow")(
                observations, noisy_actions, times
            )
            new_noisy_actions = noisy_actions + vector_field * step_size
            if self.config["clip_flow_actions"]:
                new_noisy_actions = jnp.clip(new_noisy_actions, -1, 1)
            return (new_noisy_actions,), None

        (noisy_actions,), _ = jax.lax.scan(
            func, (noisy_actions,), jnp.arange(self.config["num_flow_steps"])
        )
        if not self.config["clip_flow_actions"]:
            noisy_actions = jnp.clip(noisy_actions, -1, 1)
        return noisy_actions

    @jax.jit
    def sample_actions(self, observations, seed=None, temperature=1.0):
        action_seed, q_seed = jax.random.split(seed, 2)
        actor_noises = jax.random.normal(
            action_seed,
            (
                *observations.shape[: -len(self.config["ob_dims"])],
                self.config["num_samples"],
                self.config["action_dim"],
            ),
        )
        n_observations = jnp.repeat(
            jnp.expand_dims(observations, -2),
            self.config["num_samples"],
            axis=-2,
        )
        flow_actions = self.compute_flow_actions(actor_noises, n_observations)

        q_noises = jax.random.normal(
            q_seed,
            (*observations.shape[: -len(self.config["ob_dims"])], self.config["num_samples"], 1),
        )
        q1 = (q_noises + self.network.select("critic_flow1")(
            q_noises, jnp.zeros_like(q_noises), n_observations, flow_actions
        )).squeeze(-1)
        q2 = (q_noises + self.network.select("critic_flow2")(
            q_noises, jnp.zeros_like(q_noises), n_observations, flow_actions
        )).squeeze(-1)
        if self.config["clip_flow_returns"]:
            q1 = jnp.clip(
                q1,
                self.config["min_reward"] / (1 - self.config["discount"]),
                self.config["max_reward"] / (1 - self.config["discount"]),
            )
            q2 = jnp.clip(
                q2,
                self.config["min_reward"] / (1 - self.config["discount"]),
                self.config["max_reward"] / (1 - self.config["discount"]),
            )
        if self.config["q_agg"] == "min":
            q = jnp.minimum(q1, q2)
        elif self.config["q_agg"] == "max":
            q = jnp.maximum(q1, q2)
        elif self.config["q_agg"] == "mean":
            q = (q1 + q2) / 2
        else:
            raise ValueError(f"Unknown q_agg: {self.config['q_agg']!r}")
        if len(q.shape) > 1:
            actions = flow_actions[jnp.arange(q.shape[0]), jnp.argmax(q, axis=-1)]
        else:
            actions = flow_actions[jnp.argmax(q, axis=-1)]
        return actions

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_observations = example_batch["observations"]
        ex_actions = example_batch["actions"]
        ex_returns = ex_actions[..., :1]
        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]
        min_reward = example_batch["min_reward"]
        max_reward = example_batch["max_reward"]

        encoders = {}
        if config["encoder"] is not None:
            encoder_module = encoder_modules[config["encoder"]]
            encoders["critic_flow"] = encoder_module()
            encoders["target_critic_flow"] = encoder_module()
            encoders["actor_flow"] = encoder_module()

        critic_flow1_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("critic_flow"),
        )
        critic_flow2_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("critic_flow"),
        )
        target_critic_flow1_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("target_critic_flow"),
        )
        target_critic_flow2_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("target_critic_flow"),
        )
        actor_flow_def = ActorVectorField(
            hidden_dims=config["actor_hidden_dims"],
            action_dim=action_dim,
            layer_norm=config["actor_layer_norm"],
            encoder=encoders.get("actor_flow"),
        )

        network_info = dict(
            critic_flow1=(critic_flow1_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            critic_flow2=(critic_flow2_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            target_critic_flow1=(target_critic_flow1_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            target_critic_flow2=(target_critic_flow2_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            actor_flow=(actor_flow_def, (ex_observations, ex_actions, ex_times)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        # network_tx = optax.adam(learning_rate=config["lr"])
        
        network_tx = optax.chain(
            optax.clip_by_global_norm(1.0),  # grad clipping
            optax.adam(learning_rate=config["lr"])
        )
        
        network_params = network_def.init(init_rng, **network_args)["params"]
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network_params
        params["modules_target_critic_flow1"] = params["modules_critic_flow1"]
        params["modules_target_critic_flow2"] = params["modules_critic_flow2"]

        config["ob_dims"] = ob_dims
        config["action_dim"] = action_dim
        config["min_reward"] = min_reward
        config["max_reward"] = max_reward
        config["lambda_param"] = float(config["lambda_param"])
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name="lambda_flow",
            ob_dims=ml_collections.config_dict.placeholder(list),
            action_dim=ml_collections.config_dict.placeholder(int),
            min_reward=ml_collections.config_dict.placeholder(float),
            max_reward=ml_collections.config_dict.placeholder(float),
            lr=3e-4,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            value_hidden_dims=(512, 512, 512, 512),
            actor_layer_norm=True,
            value_layer_norm=True,
            discount=0.99,
            lambda_param=ml_collections.config_dict.placeholder(float),
            tau=0.005,
            ret_agg="mean",
            q_agg="mean",
            # Source of the successor action a' in the Bellman backup. "dataset"
            # (default) requires batch["next_actions"] (enabled in main.py for
            # lambda_flow); "current_action_legacy" reproduces the old, incorrect
            # behavior of reusing the current action as the next action.
            bootstrap_next_action="dataset",
            clip_flow_actions=True,
            clip_flow_returns=True,
            num_samples=16,
            num_flow_steps=10,
            encoder=ml_collections.config_dict.placeholder(str),
        )
    )
    return config
