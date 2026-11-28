import numpy as np

from prism.v3.region_critic import fit_foreign_fold, matched_pool


def test_matched_pool_changes_coverage_without_changing_operator_counts():
    kinds = ("angle", "angle", "torsion", "torsion", "angle", "torsion", "torsion")
    sparse = (0, 1, 2, 3)
    result = matched_pool(sparse, (4, 5, 6), kinds)
    assert sorted(kinds[i] for i in result) == sorted(kinds[i] for i in sparse)
    assert set(result) & {4, 5, 6}
    assert result == matched_pool(sparse, (4, 5, 6), kinds)


def test_prediction_and_history_tuning_never_use_held_cluster_b_scores():
    def row(cluster, rewards, history):
        return dict(cluster=cluster, family="T02", design=[[-1., 1.], [1., 0.]],
                    gain=rewards, history=history)

    rows = [row("a", [-1., 1.], [1., 2.]), row("b", [-1., 1.], [1., 2.]),
            row("held", [1000., -1000.], [1000., 0.])]
    models = fit_foreign_fold(rows, {"a": 1, "b": 1, "held": 0}, 0, ridge=.1)
    choice = models["T02"]
    assert choice["history"] == 0
    predicted = np.asarray(rows[-1]["design"]) @ choice["coefficient"] + choice["intercept"]
    assert predicted[1] > predicted[0]
    rows[-1]["gain"] = [-1000., 1000.]
    rows[-1]["history"] = [0., 1000.]
    assert models == fit_foreign_fold(rows, {"a": 1, "b": 1, "held": 0}, 0, ridge=.1)
