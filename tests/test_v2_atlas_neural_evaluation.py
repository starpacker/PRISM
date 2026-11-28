import json
from hashlib import sha256
import numpy as np

from scripts import v2_evaluate_atlas_neural_memory as ev


def test_rotamer_noise_matches_original_window_specific_seed():
    row=dict(replica=2,system="protein",origin=91,query="chi1")
    sample=789
    key=int.from_bytes(sha256(json.dumps(["protein",2,91,"chi1"]).encode()).digest()[:4],"little")
    expected=np.random.default_rng(np.random.SeedSequence([sample,key])).normal(size=(1,32,50,2))
    np.testing.assert_array_equal(ev.noise_for("T03",[row],sample,32),expected)


def test_local_contact_noise_shares_the_frozen_two_column_stream():
    r=dict(system="protein",replica=3,cluster="c",track="validation_replica_3",query="contact",origin=20)
    keys=ev.trial.forecast_seed_keys(ev.identities([r]))
    expected=ev.trial.forecast_innovations(keys,72,50,2,1)[...,:1]
    np.testing.assert_array_equal(ev.noise_for("T04",[r],72,32),expected)
