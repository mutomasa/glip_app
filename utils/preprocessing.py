import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """画像前処理クラス"""
    
    def __init__(self):
        """前処理クラスを初期化"""
        self.default_size = (800, 800)
        self.max_size = 1024
    
    def load_image(self, image_path: str) -> Optional[np.ndarray]:
        """画像を読み込み"""
        try:
            # OpenCVで画像を読み込み
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"画像の読み込みに失敗: {image_path}")
                return None
            
            return image
        except Exception as e:
            logger.error(f"画像読み込みエラー: {e}")
            return None
    
    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int] = None) -> np.ndarray:
        """画像をリサイズ"""
        if target_size is None:
            target_size = self.default_size
        
        # アスペクト比を保持してリサイズ
        height, width = image.shape[:2]
        target_width, target_height = target_size
        
        # スケールファクターを計算
        scale_x = target_width / width
        scale_y = target_height / height
        scale = min(scale_x, scale_y)
        
        # 新しいサイズを計算
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # リサイズ
        resized_image = cv2.resize(image, (new_width, new_height))
        
        return resized_image
    
    def resize_with_max_size(self, image: np.ndarray, max_size: int = None) -> np.ndarray:
        """最大サイズを指定してリサイズ"""
        if max_size is None:
            max_size = self.max_size
        
        height, width = image.shape[:2]
        
        # 最大サイズを超える場合のみリサイズ
        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
        
        return image
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """画像を正規化"""
        # 0-255の範囲に正規化
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def convert_color_space(self, image: np.ndarray, 
                           from_space: str = "BGR", 
                           to_space: str = "RGB") -> np.ndarray:
        """色空間を変換"""
        if from_space == "BGR" and to_space == "RGB":
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif from_space == "RGB" and to_space == "BGR":
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif from_space == "BGR" and to_space == "GRAY":
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif from_space == "RGB" and to_space == "GRAY":
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            logger.warning(f"未対応の色空間変換: {from_space} -> {to_space}")
            return image
    
    def enhance_image(self, image: np.ndarray, 
                     brightness: float = 1.0, 
                     contrast: float = 1.0) -> np.ndarray:
        """画像の明度とコントラストを調整"""
        # 明度とコントラストの調整
        enhanced_image = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
        return enhanced_image
    
    def apply_noise_reduction(self, image: np.ndarray, 
                            method: str = "gaussian") -> np.ndarray:
        """ノイズ除去を適用"""
        if method == "gaussian":
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif method == "median":
            return cv2.medianBlur(image, 5)
        elif method == "bilateral":
            return cv2.bilateralFilter(image, 9, 75, 75)
        else:
            logger.warning(f"未対応のノイズ除去方法: {method}")
            return image
    
    def apply_sharpening(self, image: np.ndarray) -> np.ndarray:
        """画像のシャープ化"""
        # シャープ化カーネル
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        
        sharpened = cv2.filter2D(image, -1, kernel)
        return sharpened
    
    def crop_image(self, image: np.ndarray, 
                  x: int, y: int, width: int, height: int) -> np.ndarray:
        """画像をクロップ"""
        return image[y:y+height, x:x+width]
    
    def rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """画像を回転"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        # 回転行列を取得
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # 画像を回転
        rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))
        
        return rotated_image
    
    def flip_image(self, image: np.ndarray, direction: str = "horizontal") -> np.ndarray:
        """画像を反転"""
        if direction == "horizontal":
            return cv2.flip(image, 1)
        elif direction == "vertical":
            return cv2.flip(image, 0)
        else:
            logger.warning(f"未対応の反転方向: {direction}")
            return image
    
    def get_image_info(self, image: np.ndarray) -> dict:
        """画像情報を取得"""
        if image is None:
            return {}
        
        height, width = image.shape[:2]
        channels = 1 if len(image.shape) == 2 else image.shape[2]
        dtype = str(image.dtype)
        
        return {
            "width": width,
            "height": height,
            "channels": channels,
            "dtype": dtype,
            "size_mb": (image.nbytes / (1024 * 1024))
        }
    
    def validate_image(self, image: np.ndarray) -> bool:
        """画像の妥当性をチェック"""
        if image is None:
            return False
        
        # 基本的なチェック
        if len(image.shape) < 2:
            return False
        
        height, width = image.shape[:2]
        if height <= 0 or width <= 0:
            return False
        
        # サイズのチェック
        if height > 10000 or width > 10000:
            logger.warning("画像サイズが大きすぎます")
            return False
        
        return True
    
    def preprocess_for_glip(self, image: np.ndarray) -> np.ndarray:
        """GLIP用の前処理"""
        if not self.validate_image(image):
            raise ValueError("無効な画像です")
        
        # 最大サイズでリサイズ
        image = self.resize_with_max_size(image, self.max_size)
        
        # 正規化
        image = self.normalize_image(image)
        
        # BGR to RGB変換
        image = self.convert_color_space(image, "BGR", "RGB")
        
        return image

# グローバル前処理インスタンス
preprocessor = ImagePreprocessor()
