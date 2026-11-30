from pathlib import Path

import numpy as np

from prism.v2.labels import label_future
from prism.v2.taskspec import parse_task


def test_ensemble_first_passage_matches_task_labels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from v2_p2_atlas_t11_dev import onset_cdf

    task = parse_task(dict(id='T11', observable={'op': 'gyration'},
                           prediction=dict(type='first_passage', threshold=1., direction='above',
                                           dwell_ns=.2, horizon_ns=.4, unit='nm')))
    paths = np.array([[2, 2, 0, 0], [0, 0, 2, 2], [1, 2, 0, 2], [0, 0, 0, 2]])
    labels = [label_future(task, np.r_[1., path], 0) for path in paths]
    assert [label.event_frame for label in labels] == [1, 3, None, None]
    expected = np.mean([[label.event and label.event_frame <= lead for lead in range(1, 4)]
                        for label in labels], axis=0)
    np.testing.assert_array_equal(onset_cdf(paths, 1.), expected)
