from __future__ import annotations

"""CS230-style face verification baseline (Python).

This is an educational baseline inspired by the face verification workflow:
- Build an embedding per face image.
- Enroll one or more images per identity.
- Verify whether a query image matches a claimed identity.

Folder structure for enrollment:
<enroll_dir>/
  alice/
    img1.jpg
    img2.jpg
  bob/
    img1.jpg

Example:
python faceverification.py --enroll-dir ./faces --verify-image ./query.jpg --claim-id alice
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Scale vector to unit length to make similarity comparisons stable."""

    norm = np.linalg.norm(vec) + 1e-12
    return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity in [-1, 1] between two embeddings."""

    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def triplet_loss(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray, alpha: float = 0.2) -> float:
    """Triplet loss reference from face verification literature.

    Included for CS230 conceptual alignment even though this baseline does not train
    embeddings end-to-end with triplets.
    """

    pos_dist = np.sum((anchor - positive) ** 2)
    neg_dist = np.sum((anchor - negative) ** 2)
    return float(max(pos_dist - neg_dist + alpha, 0.0))


def image_to_embedding(image_path: Path, image_size: tuple[int, int] = (96, 96)) -> np.ndarray:
    """Create a simple face embedding from one image.

    Steps:
    1) Convert to grayscale and resize.
    2) Scale pixels to [0, 1].
    3) Standardize values.
    4) Flatten and L2-normalize.
    """

    image = Image.open(image_path).convert("L").resize(image_size)
    arr = np.asarray(image, dtype=np.float32) / 255.0

    # Normalize per-image for simple illumination robustness.
    arr = (arr - np.mean(arr)) / (np.std(arr) + 1e-6)
    vec = arr.reshape(-1)
    return l2_normalize(vec)


@dataclass
class FaceVerifier:
    """Simple in-memory face verifier using mean embeddings per identity."""

    image_size: tuple[int, int] = (96, 96)
    database: dict[str, np.ndarray] = field(default_factory=dict)

    def enroll_identity(self, identity: str, image_paths: list[Path]) -> None:
        """Enroll one identity by averaging embeddings from all provided images."""

        if not image_paths:
            return
        embeddings = [image_to_embedding(p, self.image_size) for p in image_paths]
        self.database[identity] = l2_normalize(np.mean(embeddings, axis=0))

    def enroll_directory(self, enroll_dir: Path) -> None:
        """Enroll all identities from folder structure: root/<identity>/*.jpg|png|..."""

        if not enroll_dir.exists():
            raise FileNotFoundError(f"Enrollment directory not found: {enroll_dir}")

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        for identity_dir in sorted([p for p in enroll_dir.iterdir() if p.is_dir()]):
            imgs = [p for p in sorted(identity_dir.iterdir()) if p.suffix.lower() in valid_exts]
            self.enroll_identity(identity_dir.name, imgs)

    def verify(self, image_path: Path, claimed_id: str, threshold: float = 0.75) -> tuple[bool, float]:
        """Verify if query image matches claimed identity using cosine threshold."""

        if claimed_id not in self.database:
            raise KeyError(f"Unknown identity: {claimed_id}")
        query = image_to_embedding(image_path, self.image_size)
        score = cosine_similarity(query, self.database[claimed_id])
        return score >= threshold, score

    def identify(self, image_path: Path) -> tuple[str, float]:
        """Find the best matching identity in the enrolled database."""

        if not self.database:
            raise ValueError("Face database is empty. Enroll identities first.")

        query = image_to_embedding(image_path, self.image_size)
        best_id = ""
        best_score = -1.0
        for identity, emb in self.database.items():
            score = cosine_similarity(query, emb)
            if score > best_score:
                best_id, best_score = identity, score
        return best_id, best_score


def main() -> None:
    """CLI entry point: enroll identities, identify query, optionally verify claim."""

    parser = argparse.ArgumentParser(description="CS230-style face verification baseline")
    parser.add_argument("--enroll-dir", type=str, required=True, help="Root dir with identity subfolders")
    parser.add_argument("--verify-image", type=str, required=True, help="Path to query image")
    parser.add_argument("--claim-id", type=str, default="", help="Claimed identity for verification")
    parser.add_argument("--threshold", type=float, default=0.75, help="Cosine threshold for accept/reject")
    parser.add_argument("--size", type=int, default=96, help="Resize side length")
    args = parser.parse_args()

    verifier = FaceVerifier(image_size=(args.size, args.size))
    verifier.enroll_directory(Path(args.enroll_dir))

    query_path = Path(args.verify_image)
    identified_id, identified_score = verifier.identify(query_path)
    print(f"Best match: {identified_id} (score={identified_score:.4f})")

    if args.claim_id:
        ok, score = verifier.verify(query_path, args.claim_id, threshold=args.threshold)
        verdict = "ACCEPT" if ok else "REJECT"
        print(f"Claim '{args.claim_id}' -> {verdict} (score={score:.4f}, threshold={args.threshold:.2f})")


if __name__ == "__main__":
    main()
