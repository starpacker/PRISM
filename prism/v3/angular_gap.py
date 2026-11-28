"""Route the physical departure law by the current circular region."""

from dataclasses import dataclass

import numpy as np

from prism.v3.angular_phase import GAP


@dataclass(frozen=True)
class GapHazard:
    core: object
    gap: object

    def predict_proba(self,features):
        in_gap=features[:,2]==GAP
        if np.all(in_gap):
            return self.gap.predict_proba(features)
        if not np.any(in_gap):
            return self.core.predict_proba(features)
        out=np.empty((len(features),2))
        out[~in_gap]=self.core.predict_proba(features[~in_gap])
        out[in_gap]=self.gap.predict_proba(features[in_gap])
        return out
