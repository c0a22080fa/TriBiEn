# H2GCN vs GCN セレンディピティ分析 実行ガイド

## ディレクトリ構造

```
research/
├── algorithms/                     # 実行用ファイル（ここで実行）
│   ├── step1_official_h2gcn_serendipity.py          # H2GCNリンク予測
│   ├── step1_official_gcn_serendipity.py            # GCNリンク予測
│   ├── step1_official_h2gcn_clustering_serendipity.py # H2GCN+クラスタリング
│   ├── step1_official_gcn_clustering_serendipity.py # GCN+クラスタリング
│   ├── step2_pattern_mining.py     # パターンマイニング
│   └── step2_bisociation.py        # 補助分析
├── datasets/                       # データファイル
│   ├── edges.csv                   # グラフ構造データ
│   ├── nodes.csv                   # ノード情報
│   └── inknowledge.json            # 元データ
└── results/                        # 実行結果保存先
    ├── step1_trigger/              # H2GCN結果
    ├── gcn_analysis/               # GCN結果
    ├── clustering_analysis/        # クラスタリング結果
    └── step2_patterns/             # パターンマイニング結果
```

## 必要な6つの実行パターン

1. **H2GCNのリンク予測結果**
2. **GCNのリンク予測結果**
3. **H2GCNのみのパターンマイニング**
4. **H2GCNとクラスタリングのパターンマイニング**
5. **GCNのみのパターンマイニング**
6. **GCNとクラスタリングのパターンマイニング**

## 事前準備

### 1. ディレクトリ移動
```bash
cd research/algorithms
```

### 2. 必要ファイル確認（6ファイル必須）
```bash
ls -la *.py
```

必要なファイル：
- `step1_official_h2gcn_serendipity.py`
- `step1_official_gcn_serendipity.py`
- `step1_official_h2gcn_clustering_serendipity.py`
- `step1_official_gcn_clustering_serendipity.py`
- `step2_pattern_mining.py`
- `step2_bisociation.py`

## 実行コマンド

### 1. H2GCNリンク予測
```bash
python step1_official_h2gcn_serendipity.py
```

### 2. GCNリンク予測
```bash
python step1_official_gcn_serendipity.py
```

### 3. H2GCNパターンマイニング
```bash
python step2_pattern_mining.py
```

### 4. H2GCN+クラスタリング
```bash
python step1_official_h2gcn_clustering_serendipity.py
```

### 5. GCNパターンマイニング
```bash
python step2_pattern_mining.py gcn_standard
```

### 6. H2GCN+クラスタリングパターンマイニング
```bash
python step2_pattern_mining.py h2gcn_clustering
```

## 全実行（ワンライナー）
```bash
python step1_official_h2gcn_serendipity.py && \
python step1_official_gcn_serendipity.py && \
python step2_pattern_mining.py && \
python step1_official_h2gcn_clustering_serendipity.py && \
python step2_pattern_mining.py gcn_standard && \
python step2_pattern_mining.py h2gcn_clustering
```

## 実行時間目安
- H2GCN学習: 3-5分（155エポック）
- GCN学習: 2-4分（127エポック）
- パターンマイニング: 2-3分

## 実行完了確認
```bash
# 結果ファイル確認
find ../results -name "*.csv" | wc -l   # 4個のCSVファイル
find ../results -name "*.json" | wc -l  # 3個のJSONファイル
```

## トラブルシューティング

- **CUDA警告**: 無視してOK（CPU実行）
- **ファイル未発見**: `pwd`で場所確認、6ファイル存在確認
- **メモリエラー**: 通常は発生しないが、発生時は再実行

---

**重要**: 実行順序を守ること。Step1→Step2の順で実行。
