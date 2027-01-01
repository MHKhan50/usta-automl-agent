import numpy as np
import pandas as pd
from PIL import Image

from usta import core, embed


def _reviews(n=60, seed=0):
    rng = np.random.default_rng(seed)
    good = ["great service and very friendly staff", "fast delivery and excellent quality food",
            "lovely place, would come back again soon", "really helpful team and fair prices today"]
    bad = ["terrible wait and cold food again", "rude staff and wrong order delivered late",
           "dirty tables and very slow service here", "overpriced and the food was stale tonight"]
    rows = []
    for i in range(n):
        y = int(rng.random() < 0.5)
        base = (good if y else bad)[i % 4]
        rows.append({"review": f"{base} visit {i}", "price": float(rng.integers(5, 50)), "liked": y})
    return pd.DataFrame(rows)


def test_text_column_detected_and_used():
    df = _reviews()
    assert embed.is_text(df["review"]) and not embed.is_text(df["price"])
    rep = core.run(df, "liked", folds=3, boots=50)
    assert "review" not in rep.profile.dropped                  # free text is not an ID
    assert max(m for k, (m, _) in rep.cv.items() if "dummy" not in k) >= 0.8
    assert rep.test["balanced_accuracy"] >= 0.8


def test_image_column_stats(tmp_path):
    paths = []
    for i in range(12):
        p = tmp_path / f"im{i}.png"
        Image.new("RGB", (40 + i, 30), (200 if i % 2 else 10, 50, 50)).save(p)
        paths.append(str(p))
    s = pd.Series(paths)
    assert embed.is_image(s)
    X = embed.ImageEmbedder().fit(s.to_frame()).transform(s.to_frame())
    assert X.shape == (12, 29) and X[:, 0].std() > 0
    assert embed.image_stats(str(tmp_path / "missing.png")) == [0.0] * 29
