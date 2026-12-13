"""Canonical public API. Implement bodies; do not rename signatures."""

class Simulator:
    def __init__(self, cfg):
        """Return None. Create engine state and independent RNG streams."""
        raise NotImplementedError("M1: Simulator.__init__")

    def step(self, attack_policy, risks):
        """Return StepResult. Advance one tick; raise StopIteration when finished."""
        raise NotImplementedError("M1: Simulator.step")

