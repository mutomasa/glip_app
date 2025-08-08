import streamlit as st
import logging
import sys
import os
import numpy as np
import cv2
from PIL import Image
import json
from datetime import datetime

# ログ設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# プロジェクトルートをパスに追加
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# インポート
from config.settings import settings
from models.glip_model import model_manager, GLIPModel
from utils.visualization import visualizer
from utils.preprocessing import preprocessor

# ページ設定
st.set_page_config(
    page_title="GLIP Object Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# カスタムCSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """メインアプリケーション"""
    
    # ヘッダー
    st.markdown('<h1 class="main-header">🔍 GLIP Object Detection</h1>', unsafe_allow_html=True)
    
    # サイドバー
    with st.sidebar:
        st.header("⚙️ 設定")
        
        # モデル選択
        st.subheader("モデル設定")
        model_type = st.selectbox(
            "モデルタイプ",
            ["glip_tiny", "glip_large", "glip_advanced"],
            help="使用するGLIPモデルを選択してください"
        )
        
        # モデル情報の表示
        supported_models = settings.supported_models
        if model_type in supported_models:
            model_info = supported_models[model_type]
            st.info(f"""
            **{model_info['name']}**
            
            📊 サイズ: {model_info['size']}
            ⚡ 速度: {model_info['speed']}
            🎯 精度: {model_info['accuracy']}
            💾 メモリ: {model_info['memory']}
            
            {model_info['description']}
            """)
        
        # 推論設定
        st.subheader("推論設定")
        confidence_threshold = st.slider(
            "信頼度閾値",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="検出結果の信頼度閾値を設定します"
        )
        
        max_detections = st.slider(
            "最大検出数",
            min_value=1,
            max_value=100,
            value=20,
            help="最大検出数を設定します"
        )
        
        st.divider()
        
        # 画像処理設定
        st.subheader("画像処理")
        enable_preprocessing = st.checkbox(
            "前処理を有効にする",
            value=True,
            help="画像の前処理（リサイズ、正規化など）を有効にします"
        )
        
        if enable_preprocessing:
            max_image_size = st.slider(
                "最大画像サイズ",
                min_value=512,
                max_value=2048,
                value=1024,
                step=128,
                help="画像の最大サイズを設定します"
            )
        
        st.divider()
        
        # 情報
        st.subheader("ℹ️ 情報")
        st.write("**GLIP Application**")
        st.write("Microsoft GLIP")
        st.write("Version: 0.1.0")
    
    # メインコンテンツ
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 物体検出", "📊 結果分析", "⚙️ モデル管理", "📚 ヘルプ"])
    
    with tab1:
        object_detection_tab(model_type, confidence_threshold, max_detections, enable_preprocessing)
    
    with tab2:
        results_analysis_tab()
    
    with tab3:
        model_management_tab()
    
    with tab4:
        help_tab()

def object_detection_tab(model_type: str, confidence_threshold: float, 
                        max_detections: int, enable_preprocessing: bool):
    """物体検出タブ"""
    st.header("🔍 物体検出")
    
    # 画像アップロード
    uploaded_file = st.file_uploader(
        "画像をアップロードしてください",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="検出したい物体が含まれる画像をアップロードしてください"
    )
    
    if uploaded_file is not None:
        # 画像を読み込み
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        # BGRに変換（OpenCV形式）
        if len(image_array.shape) == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # 画像情報を表示
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("幅", image_array.shape[1])
        with col2:
            st.metric("高さ", image_array.shape[0])
        with col3:
            st.metric("チャンネル", image_array.shape[2] if len(image_array.shape) == 3 else 1)
        with col4:
            size_mb = image_array.nbytes / (1024 * 1024)
            st.metric("サイズ", f"{size_mb:.1f} MB")
        
        # 前処理
        if enable_preprocessing:
            try:
                image_array = preprocessor.preprocess_for_glip(image_array)
                st.success("画像の前処理が完了しました")
            except Exception as e:
                st.error(f"前処理エラー: {e}")
                return
        
        # テキストクエリ入力
        st.subheader("検出クエリ")
        text_query = st.text_input(
            "検出したい物体を記述してください",
            placeholder="例: person, car, dog, red car, person riding bicycle",
            help="自然言語で検出したい物体を記述してください。複数の物体はカンマで区切ってください。"
        )
        
        # プリセットクエリ
        st.subheader("プリセットクエリ")
        preset_queries = [
            "person",
            "car, person",
            "dog, cat",
            "red car, blue car",
            "person riding bicycle",
            "cat on table",
            "building, tree, car"
        ]
        
        cols = st.columns(len(preset_queries))
        for i, query in enumerate(preset_queries):
            with cols[i]:
                if st.button(query, key=f"preset_{i}"):
                    text_query = query
                    st.rerun()
        
        # 検出実行
        if st.button("🔍 物体検出を実行", type="primary") and text_query:
            with st.spinner("物体検出を実行中..."):
                try:
                    # モデルを取得
                    model_config = settings.get_model_config(model_type)
                    
                    # モデルが利用可能かチェック
                    if not settings.validate_model_path(model_config.model_path):
                        st.error(f"モデルファイルが見つかりません: {model_config.model_path}")
                        st.info("モデル管理タブでモデルをダウンロードしてください")
                        return
                    
                    # モデルを読み込み
                    if not model_manager.load_model(model_type, model_config.model_path, model_config.config_path):
                        st.error("モデルの読み込みに失敗しました")
                        return
                    
                    # 物体検出を実行
                    model = model_manager.get_model(model_type)
                    if model is None:
                        st.error("モデルの取得に失敗しました")
                        return
                    
                    detections = model.detect(image_array, text_query)
                    
                    # 結果を表示
                    if detections:
                        st.success(f"{len(detections)}個の物体を検出しました")
                        
                        # 検出結果を描画
                        result_image = visualizer.draw_detections(
                            image_array, detections, confidence_threshold
                        )
                        
                        # 比較表示
                        visualizer.create_comparison_view(image_array, result_image)
                        
                        # 検出結果の詳細
                        visualizer.display_detection_table(detections, confidence_threshold)
                        
                        # 結果をセッション状態に保存
                        st.session_state.detections = detections
                        st.session_state.result_image = result_image
                        st.session_state.original_image = image_array
                        st.session_state.text_query = text_query
                        
                    else:
                        st.warning("検出された物体がありません")
                        
                except Exception as e:
                    st.error(f"物体検出エラー: {e}")
                    logger.error(f"物体検出エラー: {e}")

def results_analysis_tab():
    """結果分析タブ"""
    st.header("📊 結果分析")
    
    if 'detections' not in st.session_state:
        st.info("物体検出タブで検出を実行してください")
        return
    
    detections = st.session_state.detections
    confidence_threshold = st.slider(
        "分析用信頼度閾値",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05
    )
    
    # 検出結果のサマリー
    summary = visualizer.create_detection_summary(detections, confidence_threshold)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("総検出数", summary["total_detections"])
    with col2:
        st.metric("クラス数", len(summary["class_counts"]))
    with col3:
        avg_score = np.mean([d.score for d in detections if d.score >= confidence_threshold]) if summary["total_detections"] > 0 else 0
        st.metric("平均信頼度", f"{avg_score:.3f}")
    with col4:
        st.metric("閾値", f"{confidence_threshold:.2f}")
    
    # 分布プロット
    st.subheader("検出結果の分布")
    visualizer.plot_detection_distribution(detections, confidence_threshold)
    
    # クラス別統計
    if summary["class_counts"]:
        st.subheader("クラス別統計")
        class_data = []
        for label, count in summary["class_counts"].items():
            avg_score = summary["class_avg_scores"].get(label, 0)
            class_data.append({
                "クラス": label,
                "検出数": count,
                "平均信頼度": f"{avg_score:.3f}"
            })
        
        st.dataframe(class_data, use_container_width=True)
    
    # 結果のエクスポート
    st.subheader("結果のエクスポート")
    if st.button("📥 JSONとしてエクスポート"):
        json_data = visualizer.export_results(detections, confidence_threshold)
        st.download_button(
            label="JSONファイルをダウンロード",
            data=json_data,
            file_name=f"glip_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

def model_management_tab():
    """モデル管理タブ"""
    st.header("⚙️ モデル管理")
    
    # 利用可能なモデル
    st.subheader("利用可能なモデル")
    available_models = settings.get_available_models()
    
    if available_models:
        for model_type in available_models:
            model_info = settings.supported_models[model_type]
            st.success(f"✅ {model_info['name']} - {model_info['path']}")
    else:
        st.warning("利用可能なモデルがありません")
    
    # モデルダウンロード
    st.subheader("モデルダウンロード")
    st.info("""
    GLIPモデルをダウンロードするには、以下のコマンドを実行してください：
    
    ```bash
    # モデルディレクトリの作成
    mkdir -p models
    
    # GLIP-T (Tiny) モデルのダウンロード
    wget https://penzhanwu2bbs.blob.core.windows.net/data/GLIPv1_Open/models/glip_tiny_model_o365_gvg.pth -O models/glip_tiny_model_o365_gvg.pth
    
    # GLIP-L (Large) モデルのダウンロード
    wget https://penzhanwu2bbs.blob.core.windows.net/data/GLIPv1_Open/models/glip_large_model.pth -O models/glip_large_model.pth
    ```
    """)
    
    # モデル情報
    st.subheader("モデル情報")
    supported_models = settings.supported_models
    
    for model_type, model_info in supported_models.items():
        with st.expander(f"{model_info['name']} - {model_info['description']}"):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**サイズ**: {model_info['size']}")
                st.write(f"**速度**: {model_info['speed']}")
            with col2:
                st.write(f"**精度**: {model_info['accuracy']}")
                st.write(f"**メモリ**: {model_info['memory']}")
            
            st.write(f"**パス**: {model_info['path']}")
            st.write(f"**設定**: {model_info['config']}")

def help_tab():
    """ヘルプタブ"""
    st.header("📚 ヘルプ")
    
    st.subheader("🔍 GLIPとは")
    st.markdown("""
    GLIP (Grounded Language-Image Pre-training) は、Microsoftが開発した物体検出とグラウンディングを統合したAIモデルです。
    
    **主な特徴:**
    - 自然言語クエリによる物体検出
    - ゼロショット性能
    - 高精度な物体検出
    - 統合された学習
    """)
    
    st.subheader("🎮 使用方法")
    st.markdown("""
    1. **画像アップロード**: 検出したい物体が含まれる画像をアップロード
    2. **テキストクエリ入力**: 検出したい物体を自然言語で記述
    3. **検出実行**: 「物体検出を実行」ボタンをクリック
    4. **結果確認**: 検出された物体がバウンディングボックスで表示
    """)
    
    st.subheader("💡 クエリ例")
    st.markdown("""
    - **単一物体**: `person`, `car`, `dog`
    - **複数物体**: `person, car, building`
    - **属性付き**: `red car`, `tall building`, `small dog`
    - **関係性**: `person riding bicycle`, `cat on table`
    """)
    
    st.subheader("⚙️ 設定項目")
    st.markdown("""
    - **信頼度閾値**: 検出結果の信頼度の最小値
    - **最大検出数**: 一度に検出する物体の最大数
    - **前処理**: 画像のリサイズや正規化
    - **モデル選択**: 使用するGLIPモデルの種類
    """)
    
    st.subheader("🔧 トラブルシューティング")
    st.markdown("""
    **よくある問題:**
    
    - **モデルが見つからない**: モデル管理タブでモデルをダウンロード
    - **検出結果がない**: 信頼度閾値を下げるか、クエリを変更
    - **処理が遅い**: より軽量なモデル（GLIP-T）を使用
    - **メモリ不足**: 画像サイズを小さくするか、前処理を有効にする
    """)

if __name__ == "__main__":
    main()
