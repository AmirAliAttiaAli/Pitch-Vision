import cv2
import numpy as np
from typing import List, Tuple, Optional
from sklearn.mixture import GaussianMixture
from src.detector import BBox


class TeamClusterer:
    def __init__(self, n_teams: int = 2):
        self.n_teams = n_teams
        self.gmm: Optional[GaussianMixture] = None

        self.team_colors_bgr: List[Tuple[int, int, int]] = [
            (255, 0, 0),   # Team A
            (0, 0, 255)    # Team B
        ]

        self.team_names: List[str] = [
            "Team A",
            "Team B"
        ]

        self.is_fitted: bool = False

    def crop_torso(
        self,
        frame: np.ndarray,
        bbox: BBox
    ) -> np.ndarray:
        """Crop tight central chest region to avoid neighboring player/referee overlap."""
        h = bbox.height
        w = bbox.width

        y1 = max(0, bbox.y1 + int(h * 0.20))
        y2 = min(frame.shape[0], bbox.y1 + int(h * 0.56))
        x1 = max(0, bbox.x1 + int(w * 0.28))
        x2 = min(frame.shape[1], bbox.x1 + int(w * 0.72))

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = frame[bbox.y1:bbox.y2, bbox.x1:bbox.x2]

        return crop

    def mask_grass(
        self,
        torso_bgr: np.ndarray
    ) -> np.ndarray:
        """Remove green football pitch pixels from the torso crop."""
        if torso_bgr is None or torso_bgr.size == 0:
            return torso_bgr

        hsv = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV)
        lower_green = np.array([38, 35, 35])
        upper_green = np.array([85, 255, 255])

        grass_mask = cv2.inRange(hsv, lower_green, upper_green)
        non_grass_mask = cv2.bitwise_not(grass_mask)
        non_grass_pixels = torso_bgr[non_grass_mask > 0]

        if len(non_grass_pixels) < 15:
            return torso_bgr.reshape(-1, 3)

        return non_grass_pixels

    def is_referee_yellow(self, torso_bgr: np.ndarray) -> bool:
        """
        Strict stateless neon-yellow jersey check on tight central chest crop.
        Requires >38% vivid yellow pixels (Sat>=135, Val>=135) so Barcelona players never trigger it.
        """
        if torso_bgr is None or torso_bgr.size == 0:
            return False

        non_grass = self.mask_grass(torso_bgr)
        if non_grass is None or len(non_grass) == 0:
            return False

        pixels_2d = non_grass.reshape(-1, 1, 3).astype(np.uint8)
        hsv = cv2.cvtColor(pixels_2d, cv2.COLOR_BGR2HSV).reshape(-1, 3)

        yellow_mask = (
            (hsv[:, 0] >= 21) & (hsv[:, 0] <= 35) &
            (hsv[:, 1] >= 135) &
            (hsv[:, 2] >= 135)
        )
        yellow_ratio = float(np.count_nonzero(yellow_mask)) / float(len(hsv))
        return yellow_ratio > 0.38

    def extract_dominant_color_lab(
        self,
        torso_bgr: np.ndarray
    ) -> np.ndarray:
        """Extract dominant jersey color in CIELAB space."""
        pixels = self.mask_grass(torso_bgr)
        if len(pixels) == 0:
            return np.array([128.0, 128.0, 128.0])

        pixels_bgr_2d = pixels.reshape(-1, 1, 3).astype(np.uint8)
        pixels_lab_2d = cv2.cvtColor(pixels_bgr_2d, cv2.COLOR_BGR2LAB)
        pixels_lab = pixels_lab_2d.reshape(-1, 3).astype(np.float32)

        return np.median(pixels_lab, axis=0)

    def fit_gmm(
        self,
        player_crops: List[np.ndarray]
    ) -> bool:
        """Fit GMM using player torso LAB features (excluding yellow referees)."""
        lab_features = []
        for crop in player_crops:
            if self.is_referee_yellow(crop):
                continue
            lab_vec = self.extract_dominant_color_lab(crop)
            lab_features.append(lab_vec)

        if len(lab_features) < self.n_teams * 2:
            print("⚠️ Warning: Not enough player crops to fit team clustering GMM.")
            return False

        X = np.array(lab_features, dtype=np.float32)
        self.gmm = GaussianMixture(
            n_components=self.n_teams,
            covariance_type="full",
            random_state=42
        )
        self.gmm.fit(X)
        self.is_fitted = True

        self.team_colors_bgr = []
        for mean_lab in self.gmm.means_:
            lab_pixel = np.clip(mean_lab, 0, 255).astype(np.uint8).reshape(1, 1, 3)
            bgr_pixel = cv2.cvtColor(lab_pixel, cv2.COLOR_LAB2BGR)[0, 0]
            bgr_color = (int(bgr_pixel[0]), int(bgr_pixel[1]), int(bgr_pixel[2]))
            self.team_colors_bgr.append(bgr_color)

        print("✅ GMM Team Clustering Successfully Fitted!")
        for idx, col in enumerate(self.team_colors_bgr):
            print(f"   Team {idx + 1} Centroid BGR Color: {col}")

        return True

    def predict_team(
        self,
        torso_bgr: np.ndarray,
        track_id: Optional[int] = None
    ) -> Tuple[int, float, Tuple[int, int, int]]:
        """
        Stateless per-frame prediction of team membership (0 or 1) or referee (-1).
        """
        if not self.is_fitted or self.gmm is None:
            return (0, 0.5, (255, 255, 255))

        if self.is_referee_yellow(torso_bgr):
            return (-1, 0.99, (255, 0, 255))

        lab_vec = self.extract_dominant_color_lab(torso_bgr).reshape(1, -1)
        probs = self.gmm.predict_proba(lab_vec)[0]
        team_id = int(np.argmax(probs))
        confidence = float(probs[team_id])
        color_bgr = self.team_colors_bgr[team_id]

        return (team_id, confidence, color_bgr)