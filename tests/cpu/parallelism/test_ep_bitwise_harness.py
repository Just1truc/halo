"""The EP bitwise harness: nothing between two runs of today's code, each case records what it owes, seeded changes
show up, and a raising control fails the verdict."""

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.moe.family_specs import find_moe_family_spec
from tests.common.equivalence import ep_bitwise
from tests.common.equivalence.ep_bitwise import (
    CONSTRUCTION_VARIANTS,
    FAMILIES,
    KNOWN_RAISING,
    LAUNCHES,
    SEQ,
    VARIANTS,
    assess,
    control_case,
    produce,
    unexpected_raises,
)
from tests.common.equivalence.revisions import run_in_tree
from tests.common.equivalence.tensor_records import (
    GRADIENT_PREFIX,
    case_of,
    compare_records,
    load_record,
    raised_records,
    record_deltas,
    record_paths,
)
from tests.common.models import TINY_QWEN3_MOE_CONFIG
from tests.common.repo import REPO_ROOT

CPU = LAUNCHES["cpu"][0]
GROUPED = LAUNCHES["gpu"][0]
MODULE = produce.__module__
SAMPLE_FAMILIES = ("qwen3_moe", "gpt_oss", "deepseek_v4")
ROUTER = "model.layers.0.mlp.gate.weight"
EXPERT_SHARD = "model.layers.0.mlp.gate_proj"


def _records(root, family: str, variant: str) -> dict:
    return load_record(root / CPU.label / family / variant / "rank0.pt")


def _produced(output, families, variants, **kwargs):
    produce(output, CPU, families, variants, **kwargs)
    return output


def _differences(baseline, mutated, family: str, variant: str) -> list[str]:
    [delta] = compare_records(baseline, mutated)
    assert delta["path"] == f"{CPU.label}/{family}/{variant}/rank0"
    return record_deltas(_records(baseline, family, variant), _records(mutated, family, variant))


def _hooks(record: dict, rank: int) -> list[str]:
    return record["orders"][f"rank{rank}/grad_hooks"]


@pytest.fixture(scope="module")
def roster(tmp_path_factory):
    """Once for the module (a few seconds)."""
    return _produced(tmp_path_factory.mktemp("roster"), FAMILIES, VARIANTS)


def test_only_the_known_cases_raise(roster):
    raised = raised_records(roster)
    assert {case_of(record) for record in raised} == {case for case in KNOWN_RAISING if case.startswith("cpu/")}
    assert {"cpu/gemma4_text/routing_replay", "grouped/zaya/routing_replay"} <= KNOWN_RAISING
    assert unexpected_raises(raised) == []
    assert unexpected_raises({**raised, "cpu/qwen3_moe/defaults/rank0": {}}) == ["cpu/qwen3_moe/defaults"]


def test_every_forwarding_case_records_its_loss_logits_and_gradients(roster):
    missing = []
    for record_path, path in record_paths(roster).items():
        family, variant = record_path.split("/")[1:3]
        if case_of(record_path) in KNOWN_RAISING or variant in CONSTRUCTION_VARIANTS:
            continue
        tensors = load_record(path)["tensors"]
        gradients = [name for name in tensors if name.startswith(GRADIENT_PREFIX)]
        if not {"loss", "logits"} <= tensors.keys() or not gradients or not torch.isfinite(tensors["loss"]):
            missing.append(record_path)
        replayable = find_moe_family_spec(family).supports_routing_replay
        if replayable and tensors.get("routing", torch.empty(0)).shape[:2] != (2, SEQ["cpu"]):
            missing.append(f"{record_path}: routing")
    assert missing == []


def test_each_forward_variant_records_what_sets_it_apart(roster):
    defaults, fp32 = _records(roster, "qwen3_moe", "defaults"), _records(roster, "qwen3_moe", "fp32_masters")
    dtypes = {line.split()[0]: line.split()[1] for line in fp32["orders"]["named_parameters"]}
    assert (dtypes[ROUTER], dtypes["model.embed_tokens.weight"]) == ("torch.float32", "torch.bfloat16")
    # Their sync is FSDP2's or the trainer's sweep.
    assert defaults["orders"]["grad_hooks"] == []
    assert fp32["orders"]["grad_hooks"] == []

    lora = _records(roster, "qwen3_moe", "expert_lora")["tensors"]
    assert any("lora" in name and lora[name].any() for name in lora if name.startswith(GRADIENT_PREFIX))

    replayed = _records(roster, "qwen3_moe", "routing_replay")["tensors"]["routing"]
    assert not torch.equal(replayed, defaults["tensors"]["routing"])
    assert all(len(set(row.tolist())) == row.numel() for row in replayed.reshape(-1, replayed.shape[-1]))

    biased = _records(roster, "qwen3_moe", "bias_update")["tensors"]
    loads = [tensor for name, tensor in biased.items() if name.startswith("expert_load/")]
    routed = 2 * SEQ["cpu"] * TINY_QWEN3_MOE_CONFIG["num_experts_per_tok"]
    assert loads and all(int(counts.sum()) == routed for counts in loads)


def test_each_construction_variant_records_what_sets_it_apart(roster):
    # The trainer's post-backward sweep owns every EP grad sync, so no layout registers a hook.
    for variant, layout in CONSTRUCTION_VARIANTS.items():
        for family in FAMILIES:
            record = _records(roster, family, variant)
            assert [_hooks(record, rank) for rank in range(layout.world_size)] == [[]] * layout.world_size, variant

    saved = _records(roster, "qwen3_moe", "modules_to_save")["orders"]["rank0/named_parameters"]
    assert any(".gate.modules_to_save.default.weight " in line and line.endswith(" True") for line in saved)

    shards = _records(roster, "qwen3_moe", "etp_construction")["tensors"]
    assert not torch.equal(shards[f"rank0/{EXPERT_SHARD}"], shards[f"rank1/{EXPERT_SHARD}"])


def test_the_negative_control_skips_cases_known_to_raise():
    assert control_case(CPU, ["zaya"], ["routing_replay", "defaults"]) == ("zaya", "defaults")
    assert control_case(GROUPED, FAMILIES, list(CONSTRUCTION_VARIANTS)) is None


def test_two_producer_processes_match(tmp_path):
    """Each tree's producer in its own process, as ``make verify-ep`` runs them."""
    outputs = [tmp_path / "first", tmp_path / "second"]
    for output in outputs:
        args = ["--produce", str(output), "--launch", CPU.label, "--families", *SAMPLE_FAMILIES]
        run_in_tree(REPO_ROOT, MODULE, *args)

    assert len(record_paths(outputs[0])) == len(SAMPLE_FAMILIES) * len(VARIANTS)
    assert compare_records(*outputs) == []


def test_a_rescaled_glu_combine_is_a_logit_and_gradient_delta(monkeypatch, tmp_path):
    baseline = _produced(tmp_path / "baseline", ["qwen3_moe"], ["defaults"])
    perturbed = _produced(tmp_path / "perturbed", ["qwen3_moe"], ["defaults"], perturb=True)
    combine = EPMoELayerBase._glu_combine
    monkeypatch.setattr(EPMoELayerBase, "_glu_combine", lambda self, gate, up: combine(self, gate, up) * (1 + 2**-12))
    mutated = _produced(tmp_path / "mutated", ["qwen3_moe"], ["defaults"])

    entries = _differences(baseline, mutated, "qwen3_moe", "defaults")

    assert "tensors/logits: bits differ" in " ".join(entries)
    assert any(entry.startswith(f"tensors/{GRADIENT_PREFIX}") for entry in entries)
    assert assess(baseline, mutated, perturbed)[0] == "fail"
    verdict, findings = assess(baseline, mutated, perturbed, accept=["cpu/qwen3_moe"])
    assert (verdict, len(findings["accepted"])) == ("pass", 1)


def test_a_router_master_at_another_dtype_is_a_dtype_delta(monkeypatch, tmp_path):
    baseline = _produced(tmp_path / "baseline", ["qwen3_moe"], ["one_ep_group"])

    def to_fp64(self):
        setattr(self, self._ROUTER_ATTR, getattr(self, self._ROUTER_ATTR).double())

    monkeypatch.setattr(EPMoELayerBase, "_upcast_router_to_fp32", to_fp64)

    entries = _differences(
        baseline,
        _produced(tmp_path / "mutated", ["qwen3_moe"], ["one_ep_group"]),
        "qwen3_moe",
        "one_ep_group",
    )

    assert any(entry.startswith("orders/rank0/named_parameters") and "torch.float64" in entry for entry in entries)
    assert f"tensors/rank0/{ROUTER}: torch.float32[8, 256] != torch.float64[8, 256]" in entries


def test_a_shifted_replay_selection_is_a_routing_delta(monkeypatch, tmp_path):
    baseline = _produced(tmp_path / "baseline", ["mistral4"], ["routing_replay"])
    replace = EPMoELayerBase._apply_routing_replay
    monkeypatch.setattr(
        EPMoELayerBase,
        "_apply_routing_replay",
        lambda self, indices: (replace(self, indices) + 1) % self.num_experts,
    )

    entries = _differences(
        baseline, _produced(tmp_path / "mutated", ["mistral4"], ["routing_replay"]), "mistral4", "routing_replay"
    )

    assert any(entry.startswith("tensors/routing:") for entry in entries)


def test_a_swapped_expert_tp_shard_is_a_parameter_delta(monkeypatch, tmp_path):
    baseline = _produced(tmp_path / "baseline", ["qwen3_moe"], ["etp_construction"])

    def other_rank_shard(self, tensor, dim):
        shard = self._etp_shard_size(tensor.shape[dim])
        return tensor.narrow(dim, (self.expert_tp_size - 1 - self.expert_tp_rank) * shard, shard)

    monkeypatch.setattr(EPMoELayerBase, "_etp_narrow", other_rank_shard)

    entries = _differences(
        baseline, _produced(tmp_path / "mutated", ["qwen3_moe"], ["etp_construction"]), "qwen3_moe", "etp_construction"
    )

    assert {entry.split("/")[1] for entry in entries} == {"rank0", "rank1"}
    assert all(entry.startswith("tensors/") for entry in entries)


def test_the_negative_control_differs_in_every_variant(tmp_path):
    baseline = _produced(tmp_path / "baseline", ["glm4_moe_lite"], VARIANTS)
    perturbed = _produced(tmp_path / "perturbed", ["glm4_moe_lite"], VARIANTS, perturb=True)

    deltas = compare_records(baseline, perturbed)

    assert sorted(case_of(delta["path"]) for delta in deltas) == sorted(
        f"{CPU.label}/glm4_moe_lite/{variant}" for variant in VARIANTS
    )
    assert assess(baseline, baseline, perturbed)[0] == "pass"


def test_a_negative_control_that_raises_fails_the_verdict(monkeypatch, tmp_path):
    baseline = _produced(tmp_path / "baseline", ["qwen3_moe"], ["defaults"])
    monkeypatch.setattr(ep_bitwise, "roll_expert_banks", lambda model: 0)
    control = _produced(tmp_path / "control", ["qwen3_moe"], ["defaults"], perturb=True)

    verdict, findings = assess(baseline, baseline, control)

    assert verdict == "fail"
    assert findings["negative_control"]["unseen"] == ["cpu/qwen3_moe/defaults/rank0"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
