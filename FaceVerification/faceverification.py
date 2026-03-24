from __future__ import annotations

"""CS230-style face verification baseline (Python, KNN).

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
    """Simple in-memory face verifier using K-nearest-neighbor matching."""

    image_size: tuple[int, int] = (96, 96)
    database: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def enroll_identity(self, identity: str, image_paths: list[Path]) -> None:
        """Enroll one identity by storing every embedding for KNN."""

        if not image_paths:
            return
        embeddings = [image_to_embedding(p, self.image_size) for p in image_paths]
        self.database[identity] = embeddings

    def enroll_directory(self, enroll_dir: Path) -> None:
        """Enroll all identities from folder structure: root/<identity>/*.jpg|png|..."""

        if not enroll_dir.exists():
            raise FileNotFoundError(f"Enrollment directory not found: {enroll_dir}")

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        for identity_dir in sorted([p for p in enroll_dir.iterdir() if p.is_dir()]):
            imgs = [p for p in sorted(identity_dir.iterdir()) if p.suffix.lower() in valid_exts]
            self.enroll_identity(identity_dir.name, imgs)

    def _knn_neighbors(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Return top-k nearest neighbors as (identity, cosine_score)."""

        neighbors: list[tuple[str, float]] = []
        for identity, emb_list in self.database.items():
            for emb in emb_list:
                neighbors.append((identity, cosine_similarity(query, emb)))

        neighbors.sort(key=lambda x: x[1], reverse=True)
        return neighbors[: max(1, min(k, len(neighbors)))]

    def _knn_vote(self, neighbors: list[tuple[str, float]]) -> tuple[str, float]:
        """Majority vote on top-k neighbors with avg-score tie-break."""

        counts: dict[str, int] = {}
        score_sums: dict[str, float] = {}
        for identity, score in neighbors:
            counts[identity] = counts.get(identity, 0) + 1
            score_sums[identity] = score_sums.get(identity, 0.0) + score

        winner = ""
        winner_count = -1
        winner_avg = -1.0
        for identity, count in counts.items():
            avg_score = score_sums[identity] / count
            if count > winner_count or (count == winner_count and avg_score > winner_avg):
                winner = identity
                winner_count = count
                winner_avg = avg_score

        return winner, winner_avg

    def verify(
        self,
        image_path: Path,
        claimed_id: str,
        threshold: float = 0.75,
        k: int = 3,
    ) -> tuple[bool, float]:
        """Verify if query matches claimed identity using KNN + similarity threshold."""

        if claimed_id not in self.database:
            raise KeyError(f"Unknown identity: {claimed_id}")

        query = image_to_embedding(image_path, self.image_size)
        neighbors = self._knn_neighbors(query, k)
        predicted_id, _ = self._knn_vote(neighbors)

        claimed_scores = [score for identity, score in neighbors if identity == claimed_id]
        claimed_score = float(np.mean(claimed_scores)) if claimed_scores else 0.0
        accepted = predicted_id == claimed_id and claimed_score >= threshold
        return accepted, claimed_score

    def identify(self, image_path: Path, k: int = 3) -> tuple[str, float]:
        """Find best identity using KNN voting among enrolled embeddings."""

        if not self.database:
            raise ValueError("Face database is empty. Enroll identities first.")

        query = image_to_embedding(image_path, self.image_size)
        neighbors = self._knn_neighbors(query, k)
        return self._knn_vote(neighbors)


def main() -> None:
    """CLI entry point: enroll identities, identify query, optionally verify claim."""

    parser = argparse.ArgumentParser(description="CS230-style face verification baseline")
    parser.add_argument("--enroll-dir", type=str, required=True, help="Root dir with identity subfolders")
    parser.add_argument("--verify-image", type=str, required=True, help="Path to query image")
    parser.add_argument("--claim-id", type=str, default="", help="Claimed identity for verification")
    parser.add_argument("--threshold", type=float, default=0.75, help="Cosine threshold for accept/reject")
    parser.add_argument("--k", type=int, default=3, help="Number of nearest neighbors for KNN")
    parser.add_argument("--size", type=int, default=96, help="Resize side length")
    args = parser.parse_args()

    verifier = FaceVerifier(image_size=(args.size, args.size))
    verifier.enroll_directory(Path(args.enroll_dir))

    query_path = Path(args.verify_image)
    identified_id, identified_score = verifier.identify(query_path, k=args.k)
    print(f"Best match: {identified_id} (score={identified_score:.4f})")

    if args.claim_id:
        ok, score = verifier.verify(query_path, args.claim_id, threshold=args.threshold, k=args.k)
        verdict = "ACCEPT" if ok else "REJECT"
        print(f"Claim '{args.claim_id}' -> {verdict} (score={score:.4f}, threshold={args.threshold:.2f})")


if __name__ == "__main__":
    main()
