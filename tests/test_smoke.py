from pathlib import Path

def test_repo_structure():
    assert Path("src").exists()
    assert Path("src/inference/api.py").exists()
    assert Path("src/models/train.py").exists()
