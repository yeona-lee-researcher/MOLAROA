"""Build one feature vector and one availability flag per data source.

숫자의 단위는 학습 표본에서만 맞춘다. 각 변수 뒤의 관측 표시는 결측과 실제 0을 구분한다.
"""
import numpy as np

FEATURES = {
    "survey": ["age", "female", "race", "education", "pir", "ever_smoked", "diabetes", "insured"],
    "diet": ["kcal", "fiber_g", "sugar_g", "protein_g", "food_items", "food_groups"],
    "exam": ["bmi", "hba1c"],
}
CATEGORIES = {
    "female": [0, 1], "race": [1, 2, 3, 4, 5], "education": [1, 2, 3, 4, 5],
    "ever_smoked": [0, 1], "diabetes": [0, 1, 2], "insured": [0, 1],
}


class ModalityEncoder:
    def __init__(self, feature_set="full"):
        if feature_set not in ("full", "shared"):
            raise ValueError("Choose full or shared.")
        self.feature_set = feature_set
        self.center = {}
        self.scale = {}

    def select_features(self, frame):
        if self.feature_set == "full":
            return frame
        # MCBS Survey PUF candidates. Harmonize age and income *before* numerical encoding.
        shared = frame.copy()
        shared["age"] = frame.age.ge(75).where(frame.age.notna()).astype(float)
        shared["pir"] = frame.pir.le(2).where(frame.pir.notna()).astype(float)
        for columns in FEATURES.values():
            for name in columns:
                if name not in ("age", "female", "pir"):
                    shared[name] = np.nan
        return shared

    def fit(self, train):
        """Learn continuous feature centers and scales using training respondents."""
        train = self.select_features(train)
        for columns in FEATURES.values():
            for name in columns:
                if name in CATEGORIES:
                    continue
                observed = train[name].dropna()
                self.center[name] = float(observed.mean()) if len(observed) else 0.0
                spread = float(observed.std(ddof=0)) if len(observed) else 0.0
                self.scale[name] = spread if spread > 0 else 1.0
        return self

    def transform(self, frame):
        """Return three float arrays [people, features] and bool [people, 3]."""
        frame = self.select_features(frame)
        vectors = {}
        source_flags = []
        for source, columns in FEATURES.items():
            parts = []
            observations = []
            for name in columns:
                values = frame[name].to_numpy(dtype=float)
                if name in CATEGORIES:
                    observed = np.isin(values, CATEGORIES[name])
                    for code in CATEGORIES[name]:
                        parts.append(values == code)
                else:
                    observed = np.isfinite(values)
                    standard = (values - self.center[name]) / self.scale[name]
                    parts.append(np.where(observed, standard, 0.0))
                parts.append(observed)
                observations.append(observed)
            vectors[source] = np.column_stack(parts).astype("float32")
            source_flags.append(np.any(observations, axis=0))
        available = np.column_stack(source_flags)
        return vectors, available


def as_flat_matrix(vectors):
    """Identical predictor values and missingness indicators for the baselines."""
    return np.concatenate([vectors[name] for name in FEATURES], axis=1)
