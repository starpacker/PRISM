from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import pytest

from prism.v2.operators import Structure
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task


def _structure():
    index = np.arange(24)
    xyz = np.column_stack((index * 0.3, np.sin(index), np.cos(index)))
    return Structure(
        xyz_nm=xyz[None], mass=np.ones(24), residue_index=index,
        residue_name=np.full(24, "ALA"), atom_name=np.full(24, "CA"),
        chain_id=np.full(24, "A"), element=np.full(24, "C"),
    )


def _task(left, right, direction="above"):
    def point(residue):
        return {"op": "center", "select": {"residues": [residue], "names": ["CA"]}}

    return parse_task({
        "id": f"distance_{left}_{right}_{direction}",
        "observable": {"op": "distance", "a": point(left), "b": point(right), "quantize": -1},
        "prediction": {
            "type": "first_passage", "unit": "nm", "threshold": 0.8,
            "direction": direction, "horizon_ns": 1.0, "dwell_ns": 0.2,
        },
        "protocol": {"observed_history_ns": 0.4, "stride_ns": 0.1},
    })


def test_candidates_follow_bound_atoms_and_exclude_exact_target():
    from prism.v2.context_projector import propose_context

    structure = _structure()
    left = _task(5, 13)
    right = _task(10, 21)
    options = propose_context(structure, project_query(left, structure))
    changed = propose_context(structure, project_query(right, structure))
    by_name = {option.name: option.atoms for option in options}
    assert by_name["left_backward"] == (3, 5)
    assert by_name["right_forward"] == (13, 15)
    assert by_name["bridge_backward"] == (5, 11)
    assert (5, 13) not in by_name.values()
    assert by_name != {option.name: option.atoms for option in changed}
    assert set(by_name["remote"]).isdisjoint({5, 13})


def test_group_context_binds_full_chain_target_and_compiles_centroid_distances():
    from prism.v2.context_projector import candidate_indices, context_mapping, measure_context, propose_context

    reference = _structure()
    task = parse_task({**_task(5, 13).raw, "observable": {"op": "gyration"}})
    exact = project_query(task, reference)
    candidates = propose_context(reference, exact, expanded=True)
    endpoints = next(c for c in candidates if c.name == "span_first_last")
    assert endpoints.atoms == (*range(8), *range(16, 24))
    assert exact.atom_indices == tuple(range(24))
    assert len(candidate_indices(candidates, "typed")) == len(candidate_indices(candidates, "size_matched_distance"))
    observed = replace(reference, xyz_nm=np.concatenate((reference.xyz_nm, reference.xyz_nm * 1.2)))
    measured = measure_context(observed, candidates)
    for i, candidate in enumerate(candidates):
        mapping = context_mapping(task, exact, candidate)
        assert mapping.provenance["context_atoms"] == candidate.atoms
        np.testing.assert_allclose(measured[:, i], mapping.project(observed)[:, 1], rtol=0, atol=1e-12)


def test_regional_context_uses_only_residues_of_the_bound_groups():
    from prism.v2.context_projector import propose_context

    ref = _structure()
    raw = _task(5, 13).raw
    point = lambda residues: {"op": "center", "select": {"residues": residues, "names": ["CA"]}}
    task = parse_task({**raw, "observable": {"op": "distance", "a": point([4, 5, 6]),
                                           "b": point([15, 16, 17]), "quantize": -1}})
    bound = project_query(task, ref)
    proposals = propose_context(ref, bound, expanded=True)
    assert proposals and all(set(c.atoms) <= set(bound.atom_indices) for c in proposals)
    assert all(c.node != task.observable for c in proposals)


def test_context_features_change_on_query_swap_but_require_legal_prefix():
    from prism.v2.context_projector import context_features, measure_context, propose_context

    static = _structure()
    task = _task(5, 13)
    other = _task(10, 21)
    bound, swapped = project_query(task, static), project_query(other, static)
    pool = propose_context(static, bound)
    xyz = np.repeat(static.xyz_nm, 5, axis=0)
    xyz[-1, 5, 0] += 0.09
    history = replace(static, xyz_nm=xyz)
    target = project_query(task, history).values
    context = measure_context(history, pool)
    static_inputs, full_inputs = context_features(task, static, bound, pool, target, context)
    swapped_inputs, _ = context_features(other, static, swapped, pool,
                                         project_query(other, history).values, context)
    assert static_inputs.shape[0] == len(pool)
    assert full_inputs.shape[1] > static_inputs.shape[1]
    assert not np.array_equal(static_inputs, swapped_inputs)
    np.testing.assert_allclose(context[:, 0], np.linalg.norm(xyz[:, 3] - xyz[:, 5], axis=1))
    with pytest.raises(ValueError, match="history"):
        context_features(task, static, bound, pool, target[:-1], context[:-1])


def test_gain_ranker_selects_positive_context_and_stops_on_negative_gain():
    from prism.v2.context_projector import GainRanker

    features = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    ranker = GainRanker.fit(features, features[:, 0], np.ones(4), ridge=0.01)
    assert ranker.choose(np.array([[-2.0], [1.5]]), allow_stop=True) == 1
    assert ranker.choose(np.array([[-2.0], [-1.0]]), allow_stop=True) == -1
    assert ranker.choose(np.array([[-2.0], [-1.0]]), allow_stop=False) == 1


def test_deployed_projector_keeps_exact_target_when_program_budget_excludes_context():
    from prism.v2.context_projector import GainRanker

    static = _structure()
    task = _task(5, 13)
    task = replace(task, budget=replace(task.budget, max_program_nodes=task.observable.n_nodes))
    observed = replace(static, xyz_nm=np.repeat(static.xyz_nm, 5, axis=0))
    ranker = GainRanker(np.zeros(44), np.ones(44), np.zeros(44), 1.0)
    mapping, values = ranker.project(task, static, observed, allow_stop=False)
    assert mapping.dim == 1
    np.testing.assert_allclose(values[:, 0], 2.8374284251091213)


def test_deployed_projector_rejects_a_reference_with_a_different_atom_order():
    from prism.v2.context_projector import GainRanker

    static = _structure()
    task = _task(5, 13)
    observed = replace(static, xyz_nm=np.repeat(static.xyz_nm, 5, axis=0))
    reordered = replace(static, residue_index=static.residue_index[::-1])
    ranker = GainRanker(np.zeros(44), np.ones(44), np.zeros(44), 1.0)
    with pytest.raises(ValueError, match="atom order"):
        ranker.project(task, reordered, observed)


def test_typed_candidates_match_distance_controls_and_bind_the_real_operator_support():
    from prism.v2.context_projector import (
        candidate_indices, context_mapping, encode_context, measure_context, propose_context,
    )
    from prism.v2.operators import execute

    reference = _structure()
    task = _task(5, 13)
    bound = project_query(task, reference)
    candidates = propose_context(reference, bound, expanded=True)
    typed = candidate_indices(candidates, "typed")
    distance = candidate_indices(candidates, "size_matched_distance")
    by_name = {candidate.name: candidate for candidate in candidates}

    assert len(typed) == len(distance)
    assert candidates[typed[-1]].node.op == "soft_contact"
    angle = by_name["left_bend"]
    assert angle.atoms == (4, 5, 6)
    assert set(by_name["left_bend_distance"].atoms) <= set(angle.atoms)
    assert by_name["flank_contact"].atoms == (3, 4, 14, 15)
    for i, candidate in enumerate(candidates):
        mapping = context_mapping(task, bound, candidate)
        assert mapping.dim == 2 and mapping.provenance["context_atoms"] == candidate.atoms
        np.testing.assert_allclose(measure_context(reference, candidates)[0, i], execute(candidate.node, reference)[0])
    np.testing.assert_allclose(encode_context(measure_context(reference, candidates), candidates), 0, atol=1e-14)


def test_typed_ranking_respects_operator_cost_and_query_geometry_without_task_ids():
    from prism.v2.context_projector import GainRanker, context_features, measure_context, propose_context

    reference = _structure()
    task = _task(5, 13)
    swapped = _task(10, 21)
    history = replace(reference, xyz_nm=np.repeat(reference.xyz_nm, 5, axis=0))
    bound = project_query(task, history)
    candidates = propose_context(reference, bound, expanded=True)
    values = measure_context(history, candidates)
    static, full = context_features(task, reference, bound, candidates, bound.values, values)
    _, renamed = context_features(replace(task, id="another_description"), reference, bound, candidates, bound.values, values)
    other = project_query(swapped, history)
    _, mismatch = context_features(swapped, reference, other, candidates, other.values, values)
    np.testing.assert_array_equal(full, renamed)
    assert not np.array_equal(full, mismatch)

    angle_gain = np.array([float(c.node.op == "angle") for c in candidates])
    ranker = GainRanker.fit(static, angle_gain, np.ones(len(candidates)), ridge=0.01)
    mapping, projected = ranker.project(task, reference, history, allow_stop=False, bank="typed")
    assert mapping.variables[1].node.op == "angle"
    np.testing.assert_allclose(projected, mapping.project(history), atol=1e-13)
    restricted = replace(task, budget=replace(task.budget, max_program_nodes=task.observable.n_nodes + 3))
    mapping, _ = ranker.project(restricted, reference, history, allow_stop=False, bank="typed")
    assert mapping.variables[1].node.op != "angle"


def test_stream_batch_uses_explicit_noise_and_matches_serial_rollout():
    from prism.v2.dynamics import make_windows
    from prism.v2.streaming_memory import StreamingMemory

    rng = np.random.default_rng(7)
    series = rng.normal(size=(80, 2))
    histories, futures = make_windows(series, 6)
    model = StreamingMemory.fit(histories, futures, half_life_ns=1.0, stride_ns=0.1)
    seed, steps, samples = 91, 7, 4
    innovations = np.random.default_rng(seed).normal(size=(steps, samples, 2)).transpose(1, 0, 2)
    full = model.generate_batch(histories[:2], np.broadcast_to(innovations, (2, *innovations.shape)))
    reference = np.stack([model.generate(x, steps, samples, seed) for x in histories[:2]])
    np.testing.assert_allclose(full, reference, atol=2e-15, rtol=1e-14)
    with pytest.raises(ValueError, match="history"):
        model.generate_batch(histories[:2, :-1], np.broadcast_to(innovations, (2, *innovations.shape)))


def test_batched_projector_scores_preserve_the_registered_metrics():
    from prism.v2.benchmark_scores import score_paths
    from prism.v2.labels import FutureLabel, label_future
    from scripts.v2_benchmark_atlas_context import score_ensembles
    from scripts.v2_benchmark_task_coverage import circular_energy

    rng = np.random.default_rng(24)
    paths = rng.uniform(-np.pi, np.pi, size=(2, 3, 8, 10))
    truth = rng.uniform(-np.pi, np.pi, size=(2, 10))
    label = [FutureLabel(4, 10, values=future) for future in truth]
    actual = score_ensembles(None, "T02", paths, label)
    expected = [[circular_energy(p, truth[i]) for p in batch] for i, batch in enumerate(paths)]
    np.testing.assert_allclose(actual, expected, atol=1e-14)

    task = _task(5, 13)
    paths = np.abs(paths) / np.pi
    labels = [label_future(task, np.r_[np.full(5, 0.1), future], 4)
              for future in (np.full(10, .80), np.full(10, .81))]
    actual = score_ensembles(task, "T04", paths, labels)
    expected = [[score_paths(task, p, labels[i]) for p in batch] for i, batch in enumerate(paths)]
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_t11_batched_onset_scores_match_the_legacy_evaluator():
    from prism.v2.benchmark_scores import score_paths
    from prism.v2.labels import label_future
    from scripts.v2_benchmark_atlas_context import score_ensembles

    task = parse_task({**_task(5, 13).raw, "observable": {"op": "gyration"}})
    y = np.array([.7, .9, .9, .6, .6, .6, .6, .6, .6, .6, .6])
    z = np.full_like(y, .7)
    labels = [label_future(task, trace, 0) for trace in (y, z)]
    paths = np.broadcast_to(np.stack([y[1:], z[1:]])[None, None], (2, 2, 2, 10))
    expected = [[score_paths(task, ensemble, label, survival=True) for ensemble in row]
                for row, label in zip(paths, labels, strict=True)]
    np.testing.assert_array_equal(score_ensembles(task, "T11", paths, labels), expected)


def test_matched_task_schedule_uses_risk_membership_independently_of_event_labels():
    from scripts.v2_register_atlas_multitask import matched_tasks

    queries = [dict(family="T02", task_id="phi", eligible_starts=[20, 91]),
               dict(family="T04", task_id="forming", risk_windows=[dict(start=20, event_lead=7)]),
               dict(family="T04", task_id="breaking", risk_windows=[dict(start=20, event_lead=None)])]
    chosen = matched_tasks({"system": "unit"}, queries, 20, "global")
    assert chosen["T02"] == "phi" and chosen["T04"] in {"forming", "breaking"} and chosen["T11"] == "global"
    for q in queries[1:]:
        q["risk_windows"][0]["event_lead"] = None
    assert chosen == matched_tasks({"system": "unit"}, queries[::-1], 20, "global")
    assert matched_tasks({"system": "unit"}, queries, 91, "global") is None


def test_training_folds_cannot_assign_development_or_split_a_sequence_group():
    from scripts.v2_benchmark_atlas_context import fold_assignment

    rows = [{"system": system, "cluster": cluster, "track": "train"}
            for system, cluster in (("a", "groupAB"), ("b", "groupAB"), ("c", "groupC"), ("d", "groupD"))]
    split = fold_assignment(rows, folds=3, seed=4)
    assert sorted(split) == ["groupAB", "groupC", "groupD"]
    assert sorted(split.values()) == [0, 1, 2]
    assert split == fold_assignment(rows[::-1], folds=3, seed=4)
    with pytest.raises(ValueError, match="training"):
        fold_assignment([*rows, {"system": "e", "cluster": "groupE", "track": "validation_protein"}],
                        folds=3, seed=4)


def test_held_seed_oracle_never_uses_the_innovation_draw_being_scored():
    from scripts.v2_benchmark_atlas_context import held_seed_oracle

    scores = np.array([[[0.1, 0.1], [0.0, 0.9], [0.9, 0.0]]])
    np.testing.assert_array_equal(held_seed_oracle(scores, np.array([0, 1])), [0.9])


def test_positional_task_description_resolves_index_gaps_without_changing_atom_support():
    from scripts.v2_replay_atlas_context import positional_task_description

    reference = replace(_structure(), residue_index=30 + 2 * np.arange(24))
    task = _task(40, 56)
    equivalent = positional_task_description(task, reference)
    assert equivalent.hash != task.hash
    assert equivalent.raw["observable"]["a"]["select"]["positions"] == [5]
    assert equivalent.raw["observable"]["b"]["select"]["positions"] == [13]
    original, aliased = project_query(task, reference), project_query(equivalent, reference)
    assert original.operand_atom_indices == aliased.operand_atom_indices == ((5,), (13,))
    np.testing.assert_array_equal(original.values, aliased.values)


def test_contact_refinement_uses_matched_training_targets_for_all_candidates(monkeypatch):
    from scripts import v2_benchmark_atlas_context as trial

    task = _task(5, 13)
    task = replace(task, prediction=replace(task.prediction, horizon_ns=5.0))
    target = np.exp(np.arange(76) / 100)
    context = np.column_stack((target + 0.3, target + 0.7))
    query = trial.QueryTrace(task, "T04", "formation", None, target, (), context, (), ())
    case = trial.Case({"track": "train"}, None, (query, replace(query, kind="break")))
    captured = {}

    def target_refinement(model, observed, future, **kwargs):
        captured["target"] = observed, future, kwargs
        return model, {}

    def coupled_refinement(model, observed, future, **kwargs):
        captured["coupled"] = observed, future, kwargs
        return model, {}

    monkeypatch.setattr(trial, "refine_streaming", target_refinement)
    monkeypatch.setattr(trial, "refine_coupled_target", coupled_refinement)
    models, counts, _ = trial.fit_dynamics([case], refine_contact=True)
    hx, hy, target_options = captured["target"]
    ax, ay, aux_options = captured["coupled"]
    width, horizon = task.protocol.history_frames, task.horizon_frames
    starts = np.arange(0, len(target) - width - horizon + 1, trial.controls.FIT_HOP)
    expected = np.log(target[starts[:, None] + width + np.arange(horizon)])
    np.testing.assert_array_equal(hy[:, :, 0], expected)
    np.testing.assert_array_equal(ay, np.repeat(expected, 2, axis=0))
    np.testing.assert_array_equal(ax[:, :, 0], np.repeat(hx[:, :, 0], 2, axis=0))
    np.testing.assert_array_equal(ax[1, :, 1], np.log(context[:width, 1]))
    assert aux_options["target"] == 0 and aux_options["leads"] == target_options["leads"]
    assert counts == {"distance:target": len(starts), "distance:augmented": 2 * len(starts)}
    assert models["distance", "target"].cached_scalars == 2
    assert models["distance", "augmented"].cached_scalars == 4
    with pytest.raises(ValueError, match="training"):
        trial.fit_dynamics([replace(case, metadata={"track": "validation_protein"})], refine_contact=True)


def test_operator_conditioning_fits_and_rolls_out_candidates_with_their_own_operator():
    from prism.v2.context_projector import propose_context
    from scripts import v2_benchmark_atlas_context as trial

    task, reference = _task(5, 13), _structure()
    bound = project_query(task, reference)
    candidates = propose_context(reference, bound, expanded=True)
    operators = [candidate.node.op for candidate in candidates]
    counts_per_operator = Counter(operators)
    assert set(counts_per_operator) == {"distance", "angle", "soft_contact"}
    trend = np.arange(40) / 100
    levels = {"distance": 1.0, "angle": 0.7, "soft_contact": 0.2}
    target = np.exp(trend)
    context = np.column_stack([levels[operator] + trend for operator in operators])
    query = trial.QueryTrace(task, "T04", "formation", bound, target, candidates, context, (), ())
    case = trial.Case({"track": "train"}, reference, (query,))

    models, counts, _ = trial.fit_dynamics([case], operator_conditioned=True)
    n = counts["distance:target"]
    assert counts == {
        "distance:target": n,
        **{f"distance:augmented_{op}": n * count for op, count in counts_per_operator.items()},
    }
    assert all(models["distance", f"augmented_{op}"].cached_scalars == 4 for op in counts_per_operator)

    class FixedForecast:
        def __init__(self, value, batch_size):
            self.value = value
            self.batch_size = batch_size

        def generate_batch(self, history, noise):
            assert len(history) == len(noise) == self.batch_size
            path = np.zeros_like(noise)
            path[..., 0] = np.log(self.value)
            return path

    fixed = {("distance", "target"): FixedForecast(2.0, 2)}
    fixed.update({("distance", f"augmented_{op}"): FixedForecast(levels[op], 2 * count)
                  for op, count in counts_per_operator.items()})
    indices = np.arange(task.protocol.history_frames)[None, :] + np.arange(2)[:, None]
    forecasts = list(trial.physical_forecasts(
        [("one",), ("two",)], fixed, target[indices, None], context[indices], defaultdict(float),
        family="T04", model_group="distance", steps=task.horizon_frames, candidates=candidates,
        operator_conditioned=True,
    ))
    assert len(forecasts) == len(trial.SEEDS)
    for unaugmented, augmented in forecasts:
        np.testing.assert_allclose(unaugmented, 2.0)
        assert augmented.shape == (2, len(candidates), trial.SAMPLES, task.horizon_frames)
        for column, operator in enumerate(operators):
            np.testing.assert_allclose(augmented[:, column], levels[operator])


def test_contact_measurement_records_the_event_lead_it_scores(monkeypatch):
    from scripts import v2_benchmark_atlas_context as trial

    task = _task(5, 13)
    target = np.full(26, 0.6)
    target[6:8] = 0.9
    context = np.empty((len(target), 0))
    query = trial.QueryTrace(task, "T04", "break", None, target, (), context, (), (3, 14))
    metadata = dict(system="fixture", cluster="cluster", replica=1, track="train")
    case = trial.Case(metadata, None, (query,))
    indices = np.array([0, 11])[:, None] + np.arange(task.protocol.history_frames)
    paths = np.full((2, 1, 1, task.horizon_frames), 0.9)
    monkeypatch.setattr(trial, "physical_forecasts", lambda *args, **kwargs: iter(((paths, paths[:, :0]),)))

    rows, scores = trial.measure(case, query, {}, target[indices, None], context[indices], defaultdict(float))

    assert [row["event_lead"] for row in rows] == [3, None]
    np.testing.assert_array_equal(scores[:, 0, 0], [0.0, 1.0])


def test_additional_training_paths_preserve_every_registered_innovation():
    from scripts import v2_benchmark_atlas_context as trial

    class Innovations:
        def generate_batch(self, history, noise):
            return noise

    models = {("distance", label): Innovations() for label in ("target", "augmented")}
    histories = (np.ones((2, 4, 1)), np.ones((2, 4, 2)))

    def paths(blocks):
        return list(trial.physical_forecasts(
            [("first",), ("second",)], models, *histories, defaultdict(float),
            family="T04", model_group="distance", steps=3, candidates=(), sample_blocks=blocks,
        ))

    registered, expanded = paths(1), paths(4)
    assert len(registered) == len(expanded) == len(trial.SEEDS)
    for (target_base, aux_base), (target_more, aux_more) in zip(registered, expanded, strict=True):
        assert aux_more.shape[2] == 4 * trial.SAMPLES
        np.testing.assert_array_equal(target_more[:, :, :trial.SAMPLES], target_base)
        np.testing.assert_array_equal(aux_more[:, :, :trial.SAMPLES], aux_base)
        np.testing.assert_array_equal(aux_more[:, :1], target_more)
        assert not np.array_equal(aux_more[:, :, trial.SAMPLES:2 * trial.SAMPLES], aux_base)


def test_training_sampling_stability_separates_ties_and_uses_held_seed():
    from scripts.v2_benchmark_atlas_context_sampling import stability_counts

    scores = np.array([
        [[0.0] * 3, [0.5] * 3, [0.2, 0.3, 0.4], [0.8, 0.7, 0.6]],
        [[0.0] * 3, [0.5] * 3, [0.0, 1.0, 0.0], [0.2] * 3],
        [[0.0] * 3, [0.5] * 3, [0.5] * 3, [0.8] * 3],
    ])

    result = stability_counts(scores, np.array([0, 1, 2]), fixed=0)

    assert result["windows"] == 3
    assert result["nonfixed_pairs"] == 6
    assert result["sign_flip_pairs"] == 1
    assert result["unique_winner_windows"] == 2
    assert result["same_unique_winner_windows"] == 1
    assert result["held_minus_fixed_sum"] == pytest.approx((0.3 - 0.5) + (1.4 / 3 - 0.5))


def test_linear_context_keeps_signed_model_coordinates_without_a_second_encoding():
    from scripts import v2_benchmark_atlas_context as trial

    task = _task(5, 13)
    target = np.exp(np.arange(40) / 100)
    latent = np.cos(np.arange(40)[:, None] / 3)
    query = trial.QueryTrace(task, "T04", "formation", None, target, (), latent, (), (3, 14))
    metadata = dict(system="fixture", cluster="cluster", replica=1, track="train")
    case = trial.Case(metadata, None, (query,))

    encoded, _, _ = trial.fit_dynamics([case], context_is_encoded=True)
    raw_query = replace(query, context=np.exp(latent))
    ordinary, _, _ = trial.fit_dynamics([replace(case, queries=(raw_query,))])
    for key in encoded:
        np.testing.assert_allclose(encoded[key].transition.coef, ordinary[key].transition.coef, atol=1e-11)

    indices = np.array([0, 11])[:, None] + np.arange(task.protocol.history_frames)
    _, encoded_scores = trial.measure(case, query, encoded, target[indices, None], latent[indices],
                                     defaultdict(float), context_is_encoded=True)
    _, ordinary_scores = trial.measure(case, raw_query, ordinary, target[indices, None], raw_query.context[indices],
                                       defaultdict(float))
    np.testing.assert_array_equal(encoded_scores, ordinary_scores)


def test_dynamics_artifact_uses_same_metadata_as_its_json_checkpoint():
    import json

    from scripts import v2_benchmark_atlas_context as trial

    task = _task(5, 13)
    target = np.exp(np.arange(40) / 100)
    query = trial.QueryTrace(task, "T04", "formation", None, target, (), target[:, None], (), ())
    models, counts, _ = trial.fit_dynamics([trial.Case({"track": "train"}, None, (query,))])
    diagnostics = {"distance:target": {"leads": (1, 2, 5)}}

    artifact = trial.dynamics_artifact(models, counts, diagnostics)

    assert artifact == json.loads(json.dumps(artifact))
