"""LLM 评测数据集清洗 + 基础统计（演示版）

用途：把人工标注的模型问答评测表整理成可用的标准表，并输出错误类型分布。
输入：data/sample_llm_eval.csv
输出：data/eval_clean.csv、data/error_summary.csv
运行：python scripts/clean_eval_data.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "sample_llm_eval.csv"
OUT_CLEAN = ROOT / "data" / "eval_clean.csv"
OUT_SUMMARY = ROOT / "data" / "error_summary.csv"

# 标签归一化：写错、简写、空格差异都收敛到标准值
LABEL_MAP = {
    "正确": "正确",
    "通过": "正确",
    "pass": "正确",
    "幻觉": "幻觉",
    "事实错误": "事实错误",
    "答非所问": "答非所问",
    "未判定": "未判定",
    "": "未判定",
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)  # 全部按字符串读，避免 id 变浮点
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # 1. 去掉首尾空格、全角空格
    for col in df.columns:
        df[col] = df[col].astype(str).str.replace("\u3000", " ", regex=False).str.strip()

    # 2. 丢掉关键字段全空的废行
    before = len(df)
    df = df[~((df["user_query"] == "") & (df["model_answer"] == ""))]
    print(f"[清洗] 删除空行：{before - len(df)} 条")

    # 3. 丢掉没有任何模型回答的样本（无法评测）
    df = df[df["model_answer"] != ""]

    # 4. 标签归一化
    df["label"] = df["label"].map(lambda x: LABEL_MAP.get(x.lower() if x.isascii() else x, x))
    df.loc[df["label"] == "", "label"] = "未判定"

    # 5. 答案重复的样本去重（同一问题同一回答只保留第一条）
    before = len(df)
    df = df.drop_duplicates(subset=["user_query", "model_answer"], keep="first")
    print(f"[清洗] 删除重复问答：{before - len(df)} 条")

    # 6. 只保留必要列 + 补全标注人
    df["annotator"] = df["annotator"].replace("", "未知")
    df["id"] = range(1, len(df) + 1)  # 重排连续 id
    return df.reset_index(drop=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    summary = (
        df.groupby("label").size().reset_index(name="count").sort_values("count", ascending=False)
    )
    summary["ratio"] = (summary["count"] / total * 100).round(1).astype(str) + "%"
    return summary


def main() -> None:
    raw = load(SRC)
    print(f"[读取] 原始样本：{len(raw)} 条")

    df = clean(raw)
    df.to_csv(OUT_CLEAN, index=False, encoding="utf-8-sig")
    print(f"[输出] 干净样本：{len(df)} 条 -> {OUT_CLEAN.relative_to(ROOT)}")

    summary = summarize(df)
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    print(f"[输出] 错误分布 -> {OUT_SUMMARY.relative_to(ROOT)}\n")
    print(summary.to_string(index=False))

    bad = df[df["label"] != "正确"]
    if len(df):
        print(f"\n[指标] 样本合格率(正确占比)：{len(df) - len(bad)}/{len(df)} "
              f"= {((len(df) - len(bad)) / len(df) * 100):.1f}%")


if __name__ == "__main__":
    main()
