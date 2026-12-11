import os, sys
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import crop_missing_faces as cm


def test_crop_and_locate(tmp_path):
    raw = tmp_path / "raw" / "Deep" / "CelebA" / "img"; raw.mkdir(parents=True)
    cv2.imwrite(str(raw / "000001.jpg"), (np.random.rand(200, 160, 3) * 255).astype("uint8"))
    csv = tmp_path / "a.csv"
    pd.DataFrame({"paths": ["CelebA/img/000001.jpg", "CelebA/img/missing.jpg"], "tokens": ["1", "2"],
                  "new_tokens": ["1", "2"], "dataset": ["CelebA"] * 2, "class": [3, 4]}).to_csv(csv, index=False)
    crops = tmp_path / "out" / "crops"
    cm.main(["--annotations", str(csv), "--raw-root", str(tmp_path / "raw"), "--crops-root", str(crops)],
            detector=lambda im: [(0.25, 0.2, 0.4, 0.4)])
    f = crops / "3" / "1000001_face_1.jpg"
    assert f.exists() and cv2.imread(str(f)).shape == (300, 300, 3)
    # second run is a no-op (resumable)
    cm.main(["--annotations", str(csv), "--raw-root", str(tmp_path / "raw"), "--crops-root", str(crops)],
            detector=lambda im: [])
    assert f.exists()
