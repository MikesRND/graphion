"""Inspect a linear classifier on a feature vector with no sampling frequency."""

from contextlib import suppress
from fractions import Fraction

import numpy as np

from graphion import Array, Block, Ctx, In, Out, Param, State


class LinearScores(Block):
    """Score two classes from three features (length, width and thickness)."""

    features: Array = In(3)
    weights: Array = Param()
    scores: Array = Out(2)

    def process(self):
        """Write one dot product per class."""
        np.matmul(self.weights, self.features, out=self.scores)


class Rectifier(Block):
    """Keep positive class scores."""

    scores: Array = In(2)
    positive: Array = Out(2)

    def process(self):
        """Clip negative evidence to zero."""
        np.maximum(self.scores, 0, out=self.positive)


class Margin(Block):
    """Compare the two classes when the classifier requests a decision."""

    scores: Array = In(2)
    margin: Array = Out(1)
    evaluations: int = State(default=0)

    def process(self):
        """Write the signed score difference and count this decision."""
        self.margin[0] = self.scores[0] - self.scores[1]
        self.evaluations += 1


class Classifier(Block):
    """Score every input and evaluate a decision margin on odd iterations."""

    features: Array = In(3)
    positive_scores: Array = Out(2)
    iterations: int = State(default=0)

    def build(self):
        """Connect the input vector to the scoring stage."""
        self.linear = self.child("linear", LinearScores(weights=np.array([[1.0, -1.0, 2.0], [-1.0, 1.0, 0.0]])))
        self.rectifier = self.child("rectifier", Rectifier())
        self.review = self.child("review", Margin())
        self.connect(self, "features", self.linear, "features")
        self.connect(self.linear, "scores", self.rectifier, "scores")
        self.connect(self.rectifier, "positive", self, "positive_scores")
        self.connect(self.rectifier, "positive", self.review, "scores")

    def process(self):
        """Run the scorer before its consumer."""
        self.linear.run()
        self.rectifier.run()
        self.iterations += 1
        if self.iterations % 2:
            self.review.run()


def build(features=None):
    """Return the same bound model to the live inspector or the script-owned loop."""
    model = Classifier()
    model.setup(Ctx(rate=Fraction(1), n=1, channels=1))
    model.features = np.array([4.0, 1.0, 2.0]) if features is None else features
    return model


def main():
    """Run a script-owned inference loop and publish from its iteration boundaries."""
    import argparse
    import time

    from spikes.inspection.server import inspect_host

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--observe-calls", action="store_true", help="track production ticks and show block calls")
    args = parser.parse_args()
    # Graphion exposes inputs as read-only views. The host keeps the writable storage it bound.
    features = np.array([4.0, 1.0, 2.0])
    root = build(features)
    inputs = ([4.0, 1.0, 2.0], [2.0, 3.0, 4.0])
    with inspect_host("feature scores", port=args.port, observe_calls=args.observe_calls) as host:
        iteration = 0
        host.progress(root, "classifier", iteration, None)
        while True:
            features[...] = inputs[iteration % len(inputs)]
            root.run()
            iteration += 1
            host.progress(root, "classifier", iteration, None)
            time.sleep(0.25)


if __name__ == "__main__":
    # Use the importable model definitions in both modes so saved probes rebind across a restart.
    from spikes.inspection.feature_scores import main as run_host

    with suppress(KeyboardInterrupt):
        run_host()
