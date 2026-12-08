"""Stage1 class indices and explicit, versioned Stage2 filter routing."""
import numpy as np

MODES = ('original', 'enhance', 'certificate', 'background', 'photo')
SELECTORS = ('auto', 'none') + MODES
LABELS = ('0_A白色图像', '1_B渐变色票据和纯色纸张', '2_B证件和荣誉证书',
          '3_C全彩', '4_AC半彩', '5_C非文档全彩', '6_AD白亮')
CLASS_TO_MODE = ('background', 'certificate', 'certificate', 'enhance',
                 'enhance', 'enhance', 'enhance')


def select_modes(selectors, probabilities):
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.shape != (7,) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Stage1 must return seven finite nonnegative class probabilities')
    if not np.isclose(scores.sum(), 1., atol=1e-5):
        raise ValueError('Stage1 classification must use softmax probabilities')
    if not selectors or len(set(selectors)) != len(selectors) or any(s not in SELECTORS for s in selectors):
        raise ValueError('Invalid or duplicate filter selectors')
    if 'none' in selectors and len(selectors) != 1:
        raise ValueError('none must be used alone: it bypasses Stage2')
    class_id = int(scores.argmax())
    resolved = []
    for selector in selectors:
        mode = CLASS_TO_MODE[class_id] if selector == 'auto' else selector
        if mode != 'none' and mode not in resolved:
            resolved.append(mode)
    return resolved, dict(class_id=class_id, label=LABELS[class_id], probabilities=scores.tolist(),
                          auto_mode=CLASS_TO_MODE[class_id], requested=list(selectors),
                          resolved=resolved, stage2_skipped=not resolved)
