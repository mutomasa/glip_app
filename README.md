# GLIP Streamlit Application

GLIP (Grounded Language-Image Pre-training) を使用した物体検出とグラウンディング機能を持つStreamlitアプリケーションです。

## 🎯 GLIPとは

GLIPは、Microsoftが開発した**Grounded Language-Image Pre-training**モデルです。従来の物体検出と自然言語処理を統合し、テキストクエリに基づいて画像内の物体を検出・グラウンディング（位置特定）できる画期的なAIモデルです。

### 🔍 主な特徴

1. **統合された学習**: 物体検出とグラウンディングを同時に学習
2. **ゼロショット性能**: 新しいカテゴリでも事前学習なしで検出可能
3. **自然言語理解**: 自然なテキストクエリで物体を検索
4. **高精度**: 従来の物体検出モデルを上回る性能

### 🏗️ アーキテクチャ

GLIPは以下の主要コンポーネントで構成されています：

- **Backbone**: Swin Transformer または ResNet
- **Language Encoder**: BERTベースのテキストエンコーダー
- **Vision-Language Fusion**: 画像とテキストの特徴を融合
- **Detection Head**: バウンディングボックスとクラス予測

#### 🌟 Swin Transformer バックボーン

現在のGLIPアプリケーションは **Swin Transformer** をバックボーンとして使用しています。Swin Transformerは、Microsoftが開発した階層的なVision Transformerで、以下の特徴があります：

##### Swin Transformerの主な特徴

1. **階層的アーキテクチャ**
   - 4つのステージで構成され、各ステージで解像度が1/2に削減
   - マルチスケール特徴マップの生成が可能
   - 物体検出タスクに適した設計

2. **シフトウィンドウ機構**
   - ローカルウィンドウ内で自己注意を計算
   - ウィンドウをシフトさせることで、ウィンドウ間の接続を実現
   - 計算効率が高く、大規模画像にも対応可能

3. **計算効率**
   - 通常のVision Transformerと比較して計算量が線形スケール
   - 画像サイズに対してO(N)の計算複雑度（通常のViTはO(N²)）

##### Swin-T (Tiny) モデルの仕様

本アプリケーションで使用している **Swin-T** モデルの詳細：

| パラメータ | 値 |
|-----------|---|
| パラメータ数 | 約28M |
| レイヤー数 | [2, 2, 6, 2] |
| チャンネル数 | 96 |
| 注意ヘッド数 | [3, 6, 12, 24] |
| ウィンドウサイズ | 7×7 |
| パッチサイズ | 4×4 |

##### アーキテクチャ詳細

```
入力画像 (H×W×3)
    ↓
パッチ分割 + 線形埋め込み (H/4×W/4×C)
    ↓
ステージ1: Swin Transformerブロック×2
    ↓
パッチマージング (H/8×W/8×2C)
    ↓
ステージ2: Swin Transformerブロック×2
    ↓
パッチマージング (H/16×W/16×4C)
    ↓
ステージ3: Swin Transformerブロック×6
    ↓
パッチマージング (H/32×W/32×8C)
    ↓
ステージ4: Swin Transformerブロック×2
    ↓
マルチスケール特徴マップ
```

##### GLIPでの活用

GLIPでは、Swin Transformerから抽出された階層的な特徴マップを以下のように活用：

1. **マルチスケール特徴抽出**: 異なる解像度の特徴マップを統合
2. **言語特徴との融合**: 各レベルの視覚特徴とテキスト特徴を融合
3. **高精度な位置特定**: 階層的特徴により、小さな物体から大きな物体まで正確に検出

### 📊 技術的詳細

#### 学習方法
- **Unified Learning**: 物体検出とグラウンディングを統一的に学習
- **Contrastive Learning**: 画像-テキストペアの対比学習
- **Multi-task Training**: 複数のタスクを同時に学習

#### 推論プロセス
1. 入力画像とテキストクエリを受け取り
2. 画像とテキストの特徴を抽出
3. 特徴を融合して物体候補を生成
4. バウンディングボックスと信頼度スコアを出力

## 🚀 アプリケーション機能

### 1. 物体検出 (Object Detection)
- 画像内の物体を自動検出
- バウンディングボックスとクラスラベルを表示
- 信頼度スコア付きの結果

### 2. グラウンディング (Grounding)
- テキストクエリに基づく物体検索
- 自然言語での物体指定
- 複数物体の同時検出

### 3. インタラクティブ機能
- リアルタイム画像アップロード
- カスタムテキストクエリ入力
- 結果の可視化とエクスポート

## 📦 セットアップ

### 前提条件
- Python 3.8以上
- CUDA対応GPU（推奨）
- 8GB以上のRAM

### 1. 依存関係のインストール

```bash
# uvを使用したインストール
uv sync

# または従来のpip
pip install -e .
```

### 2. GLIPモデルのダウンロード

```bash
# モデルディレクトリの作成
mkdir -p models

# GLIP-T (Tiny) モデルのダウンロード
wget https://penzhanwu2bbs.blob.core.windows.net/data/GLIPv1_Open/models/glip_tiny_model_o365_gvg.pth -O models/glip_tiny_model_o365_gvg.pth

# GLIP-L (Large) モデルのダウンロード（オプション）
wget https://penzhanwu2bbs.blob.core.windows.net/data/GLIPv1_Open/models/glip_large_model.pth -O models/glip_large_model.pth
```

### 3. アプリケーションの起動

```bash
streamlit run app.py
```

## 🎮 使用方法

### 基本的な使い方

1. **画像アップロード**: アップロードボタンから画像を選択
2. **テキストクエリ入力**: 検出したい物体を自然言語で記述
   - 例: "a person", "red car", "cat and dog"
3. **検出実行**: "Detect Objects"ボタンをクリック
4. **結果確認**: 検出された物体がバウンディングボックスで表示

### 高度な機能

#### 複数物体の検出
```
"person, car, building"
```

#### 属性付き検出
```
"red car", "tall building", "small dog"
```

#### 関係性の検出
```
"person riding bicycle", "cat on table"
```

## 🔧 設定

### 環境変数

`.env`ファイルを作成して以下の設定を行います：

```env
# モデル設定
GLIP_MODEL_PATH=models/glip_tiny_model_o365_gvg.pth
GLIP_CONFIG_PATH=configs/pretrain/glip_T_Swin_T_O365.yaml

# 推論設定
CONFIDENCE_THRESHOLD=0.5
NMS_THRESHOLD=0.5
MAX_DETECTIONS=100

# アプリケーション設定
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
```

### モデル選択

アプリケーションでは以下のGLIPモデルをサポートしています：

- **GLIP-T (Tiny)**: 軽量で高速、一般的な用途に最適
- **GLIP-L (Large)**: 高精度、計算リソースが豊富な場合に推奨
- **GLIP-A (Advanced)**: 知識拡張機能付き

## 📊 性能比較

| モデル | サイズ | 速度 | 精度 | メモリ使用量 |
|--------|--------|------|------|-------------|
| GLIP-T | 小 | 高速 | 良好 | 低 |
| GLIP-L | 大 | 中速 | 高 | 高 |
| GLIP-A | 大 | 中速 | 最高 | 高 |

## 🎯 応用例

### 1. 自動車業界
- 車両の損傷検出
- 駐車場の空きスペース検出
- 交通標識の認識

### 2. 小売業界
- 商品棚の在庫管理
- 顧客行動分析
- セキュリティ監視

### 3. 医療業界
- 医療画像の異常検出
- 手術器具の追跡
- 患者の行動監視

### 4. 農業業界
- 作物の病害検出
- 収穫時期の判定
- 農機具の自動化

## 🔬 技術的詳細

### モデルアーキテクチャ

```
Input Image + Text Query
         ↓
   Feature Extraction
         ↓
Vision-Language Fusion
         ↓
  Unified Detection Head
         ↓
Bounding Boxes + Scores
```

### 学習データ

GLIPは以下のデータセットで学習されています：

- **Objects365**: 365カテゴリ、約200万枚の画像
- **Visual Genome**: 視覚的関係性データ
- **COCO**: 80カテゴリの物体検出データ

### 評価指標

- **mAP**: Mean Average Precision
- **AP50**: Average Precision at IoU=0.5
- **AP75**: Average Precision at IoU=0.75

## 🛠️ 開発者向け情報

### プロジェクト構造

```
glip_app/
├── app.py                 # メインStreamlitアプリケーション
├── config/
│   ├── __init__.py
│   └── settings.py        # 設定管理
├── models/
│   ├── __init__.py
│   └── glip_model.py      # GLIPモデルラッパー
├── utils/
│   ├── __init__.py
│   ├── visualization.py   # 可視化機能
│   └── preprocessing.py   # 前処理機能
├── data/
│   └── sample_images/     # サンプル画像
└── tests/
    └── test_models.py     # テストコード
```

### API リファレンス

#### GLIPModel クラス

```python
class GLIPModel:
    def __init__(self, model_path: str, config_path: str):
        """GLIPモデルを初期化"""
    
    def detect(self, image: np.ndarray, text_query: str) -> List[Detection]:
        """物体検出を実行"""
    
    def get_model_info(self) -> Dict[str, Any]:
        """モデル情報を取得"""
```

#### Detection クラス

```python
class Detection:
    bbox: List[float]      # [x1, y1, x2, y2]
    score: float           # 信頼度スコア
    label: str             # クラスラベル
    category_id: int       # カテゴリID
```

## 📚 参考文献

1. [GLIP: Grounded Language-Image Pre-training](https://arxiv.org/abs/2112.03857)
2. [GLIPv2: Unifying Localization and Vision-Language Understanding](https://arxiv.org/abs/2206.05836)
3. [Microsoft GLIP GitHub Repository](https://github.com/microsoft/GLIP)


## 📄 ライセンス

このプロジェクトはMITライセンスの下で公開されています。詳細は[LICENSE](LICENSE)ファイルを参照してください。

## 🙏 謝辞

- Microsoft Research のGLIP開発チーム
- Detectron2 フレームワークの開発者
- オープンソースコミュニティ