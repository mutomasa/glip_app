import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Tuple, Optional
import streamlit as st
from models.glip_model import Detection
import logging

logger = logging.getLogger(__name__)

class GLIPVisualizer:
    """GLIP検出結果の可視化クラス"""
    
    def __init__(self):
        """可視化クラスを初期化"""
        self.colors = self._generate_colors()
        self.font_scale = 0.6
        self.thickness = 2
    
    def _generate_colors(self, num_colors: int = 20) -> List[Tuple[int, int, int]]:
        """色のパレットを生成"""
        # カラフルな色のパレット
        colors = [
            (255, 0, 0),    # 赤
            (0, 255, 0),    # 緑
            (0, 0, 255),    # 青
            (255, 255, 0),  # 黄
            (255, 0, 255),  # マゼンタ
            (0, 255, 255),  # シアン
            (255, 128, 0),  # オレンジ
            (128, 0, 255),  # 紫
            (0, 128, 255),  # ライトブルー
            (255, 0, 128),  # ピンク
            (128, 255, 0),  # ライトグリーン
            (0, 255, 128),  # ライトシアン
            (255, 128, 128), # ライトピンク
            (128, 128, 255), # ライトパープル
            (255, 255, 128), # ライトイエロー
            (128, 255, 255), # ライトシアン
            (255, 128, 255), # ライトマゼンタ
            (128, 255, 128), # ライトグリーン
            (255, 192, 128), # サーモン
            (192, 128, 255), # ラベンダー
        ]
        return colors[:num_colors]
    
    def draw_detections(self, image: np.ndarray, detections: List[Detection], 
                       confidence_threshold: float = 0.5) -> np.ndarray:
        """検出結果を画像に描画"""
        if image is None:
            return None
        
        # 画像のコピーを作成
        result_image = image.copy()
        
        # 検出結果をフィルタリング
        filtered_detections = [d for d in detections if d.score >= confidence_threshold]
        
        # 検出結果を描画
        for i, detection in enumerate(filtered_detections):
            color = self.colors[i % len(self.colors)]
            
            # バウンディングボックスを描画
            x1, y1, x2, y2 = map(int, detection.bbox)
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, self.thickness)
            
            # ラベルとスコアを描画
            label = f"{detection.label}: {detection.score:.2f}"
            self._draw_text(result_image, label, (x1, y1 - 10), color)
        
        return result_image
    
    def _draw_text(self, image: np.ndarray, text: str, position: Tuple[int, int], 
                   color: Tuple[int, int, int]):
        """テキストを描画"""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = self.font_scale
        thickness = 1
        
        # テキストのサイズを取得
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        # 背景の四角形を描画
        x, y = position
        cv2.rectangle(image, (x, y - text_height - baseline), 
                     (x + text_width, y + baseline), color, -1)
        
        # テキストを描画（白文字）
        cv2.putText(image, text, (x, y), font, font_scale, (255, 255, 255), thickness)
    
    def create_detection_summary(self, detections: List[Detection], 
                                confidence_threshold: float = 0.5) -> dict:
        """検出結果のサマリーを作成"""
        filtered_detections = [d for d in detections if d.score >= confidence_threshold]
        
        # クラスごとの統計
        class_counts = {}
        class_scores = {}
        
        for detection in filtered_detections:
            label = detection.label
            if label not in class_counts:
                class_counts[label] = 0
                class_scores[label] = []
            
            class_counts[label] += 1
            class_scores[label].append(detection.score)
        
        # 平均スコアを計算
        class_avg_scores = {}
        for label, scores in class_scores.items():
            class_avg_scores[label] = np.mean(scores)
        
        return {
            "total_detections": len(filtered_detections),
            "class_counts": class_counts,
            "class_avg_scores": class_avg_scores,
            "confidence_threshold": confidence_threshold
        }
    
    def plot_detection_distribution(self, detections: List[Detection], 
                                   confidence_threshold: float = 0.5):
        """検出結果の分布をプロット"""
        filtered_detections = [d for d in detections if d.score >= confidence_threshold]
        
        if not filtered_detections:
            st.warning("指定された信頼度閾値以上の検出結果がありません")
            return
        
        # クラスごとのカウント
        class_counts = {}
        for detection in filtered_detections:
            label = detection.label
            class_counts[label] = class_counts.get(label, 0) + 1
        
        # プロット
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # クラス分布
        labels = list(class_counts.keys())
        counts = list(class_counts.values())
        
        ax1.bar(labels, counts, color='skyblue')
        ax1.set_title('検出されたクラスの分布')
        ax1.set_xlabel('クラス')
        ax1.set_ylabel('検出数')
        ax1.tick_params(axis='x', rotation=45)
        
        # 信頼度スコアの分布
        scores = [d.score for d in filtered_detections]
        ax2.hist(scores, bins=20, color='lightcoral', alpha=0.7)
        ax2.set_title('信頼度スコアの分布')
        ax2.set_xlabel('信頼度スコア')
        ax2.set_ylabel('頻度')
        ax2.axvline(confidence_threshold, color='red', linestyle='--', 
                   label=f'閾値 ({confidence_threshold})')
        ax2.legend()
        
        plt.tight_layout()
        st.pyplot(fig)
    
    def display_detection_table(self, detections: List[Detection], 
                               confidence_threshold: float = 0.5):
        """検出結果をテーブル形式で表示"""
        filtered_detections = [d for d in detections if d.score >= confidence_threshold]
        
        if not filtered_detections:
            st.warning("指定された信頼度閾値以上の検出結果がありません")
            return
        
        # テーブルデータを準備
        table_data = []
        for i, detection in enumerate(filtered_detections):
            table_data.append({
                "ID": i + 1,
                "クラス": detection.label,
                "信頼度": f"{detection.score:.3f}",
                "バウンディングボックス": f"[{detection.bbox[0]:.1f}, {detection.bbox[1]:.1f}, {detection.bbox[2]:.1f}, {detection.bbox[3]:.1f}]",
                "カテゴリID": detection.category_id
            })
        
        # Streamlitでテーブルを表示
        st.subheader("検出結果詳細")
        st.dataframe(table_data, use_container_width=True)
    
    def create_comparison_view(self, original_image: np.ndarray, 
                              result_image: np.ndarray):
        """元画像と結果画像を比較表示"""
        if original_image is None or result_image is None:
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("元画像")
            st.image(original_image, channels="BGR", use_column_width=True)
        
        with col2:
            st.subheader("検出結果")
            st.image(result_image, channels="BGR", use_column_width=True)
    
    def export_results(self, detections: List[Detection], 
                      confidence_threshold: float = 0.5) -> str:
        """検出結果をJSON形式でエクスポート"""
        import json
        
        filtered_detections = [d for d in detections if d.score >= confidence_threshold]
        
        export_data = {
            "metadata": {
                "confidence_threshold": confidence_threshold,
                "total_detections": len(filtered_detections),
                "export_timestamp": str(np.datetime64('now'))
            },
            "detections": [
                {
                    "bbox": detection.bbox,
                    "score": detection.score,
                    "label": detection.label,
                    "category_id": detection.category_id
                }
                for detection in filtered_detections
            ]
        }
        
        return json.dumps(export_data, indent=2, ensure_ascii=False)

# グローバル可視化インスタンス
visualizer = GLIPVisualizer()
