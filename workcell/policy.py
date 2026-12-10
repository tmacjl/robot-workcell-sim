"""Phase-conditioned behaviour cloning for a fixed, class-routed sorting station."""
import numpy as np

from layout import ITEMS

def features(delta):
    x, y = (np.asarray(delta) / .02).T
    return np.stack((np.ones_like(x), x, y, x*x, x*y, y*y), axis=-1)

class SortingPolicy:
    def __init__(self, names, centers, weights):
        self.names = list(names)
        self.centers = centers
        self.weights = weights

    @classmethod
    def fit(cls, demonstrations):
        centers = []
        weights = []
        for key in ITEMS:
            samples = [(xy, actions) for k, xy, actions in demonstrations if k == key]
            if len(samples) < 10:
                raise ValueError(f"Only {len(samples)} successful demonstrations for {key}")
            xy = np.stack([obs for obs, _ in samples])
            actions = np.stack([action for _, action in samples])
            center = xy.mean(axis=0)
            X = features(xy - center)
            coefficients = np.linalg.lstsq(X, actions.reshape(len(samples), -1), rcond=1e-8)[0]
            centers.append(center)
            weights.append(coefficients.reshape((X.shape[1], *actions.shape[1:])))
        return cls(list(ITEMS), np.array(centers), np.array(weights))

    def predict(self, key, xy):
        i = self.names.index(key)
        actions = np.tensordot(features(np.asarray(xy) - self.centers[i]), self.weights[i], axes=1)
        actions[:, 6] = np.clip(actions[:, 6], 0., .060)
        return actions

    def save(self, path):
        np.savez_compressed(path, names=self.names, centers=self.centers, weights=self.weights)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["names"].tolist(), data["centers"], data["weights"])
