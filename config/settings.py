"""
GLIP Application Settings
"""
import os
from dataclasses import dataclass
from typing import Dict, Any, List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

@dataclass
class ModelConfig:
    """GLIP model configuration"""
    model_path: str
    config_path: str
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.5
    max_detections: int = 100
    device: str = "cpu"

@dataclass
class AppConfig:
    """Application configuration"""
    debug: bool = os.getenv("DEBUG", "False").lower() == "true"
    max_upload_size: int = int(os.getenv("MAX_UPLOAD_SIZE", "200"))
    server_port: int = int(os.getenv("STREAMLIT_SERVER_PORT", "8501"))
    server_address: str = os.getenv("STREAMLIT_SERVER_ADDRESS", "localhost")

class Settings:
    """Application settings"""
    
    def __init__(self):
        self.app = AppConfig()
        
        # Supported GLIP models with detailed information
        self.supported_models = {
            "glip_tiny": {
                "name": "GLIP-T (Tiny)",
                "path": "models/glip_tiny_model_o365_gvg.pth",
                "config": "configs/glip_tiny_o365_gvg.yaml",
                "description": "軽量で高速なGLIPモデル",
                "size": "130MB",
                "speed": "高速",
                "accuracy": "中",
                "memory": "低"
            },
            "glip_large": {
                "name": "GLIP-L (Large)",
                "path": "models/glip_large_model.pth",
                "config": "configs/glip_large.yaml",
                "description": "高精度な標準GLIPモデル",
                "size": "590MB",
                "speed": "中速",
                "accuracy": "高",
                "memory": "中"
            },
            "glip_advanced": {
                "name": "GLIP-A (Advanced)",
                "path": "models/glip_advanced_model.pth",
                "config": "configs/glip_advanced.yaml",
                "description": "最高精度の拡張GLIPモデル",
                "size": "1.2GB",
                "speed": "低速",
                "accuracy": "最高",
                "memory": "高"
            }
        }
    
    def get_model_config(self, model_type: str) -> ModelConfig:
        """Get model configuration by model type"""
        if model_type not in self.supported_models:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        model_info = self.supported_models[model_type]
        return ModelConfig(
            model_path=model_info["path"],
            config_path=model_info["config"],
            confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.5")),
            nms_threshold=float(os.getenv("NMS_THRESHOLD", "0.5")),
            max_detections=int(os.getenv("MAX_DETECTIONS", "100")),
            device=os.getenv("DEVICE", "cpu")
        )
    
    def validate_model_path(self, model_path: str) -> bool:
        """Validate if model file exists"""
        return os.path.exists(model_path)
    
    def get_available_models(self) -> List[str]:
        """Get list of available models (where model files exist)"""
        available = []
        for model_type, model_info in self.supported_models.items():
            if self.validate_model_path(model_info["path"]):
                available.append(model_type)
        return available
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get model information by name"""
        return self.supported_models.get(model_name, {})
    
    def list_models(self) -> list:
        """List all supported models"""
        return list(self.supported_models.keys())

# Global settings instance
settings = Settings()
