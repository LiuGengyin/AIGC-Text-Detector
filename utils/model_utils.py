"""
与 UCAS TextGenAdvTrack AI_Text Detection 官方 ``utils/model_utils.py`` 兼容。

输出 ``text_prediction`` 需为 **人类撰写概率**（越高越像 human_text）。
官方标签：0=machine_text，1=human_text。
本仓库模型 id2label：0=human，1=ai，与官方 human=1 在概率意义上对齐。
"""


def adjust_prediction_score(pred_label: str, pred_score: float, model_type: str) -> float:
    """
    将 pipeline 风格输出转为 P(human)。

    Args:
        pred_label: 模型返回的类别名（如 human / ai）
        pred_score: 该预测类别的置信度
        model_type: ``run1``、``distilroberta-run1`` 等

    Returns:
        人类撰写概率，取值 [0, 1]
    """
    label = str(pred_label).lower()

    if model_type in ("run1", "distilroberta-run1", "distilroberta"):
        # 0=human, 1=ai；score 为预测类概率
        if label in ("human", "0"):
            return float(pred_score)
        if label in ("ai", "machine", "1"):
            return 1.0 - float(pred_score)
        # 兼容 HF 默认 LABEL_0 / LABEL_1
        if "0" in label or "human" in label:
            return float(pred_score)
        return 1.0 - float(pred_score)

    return float(pred_score)
