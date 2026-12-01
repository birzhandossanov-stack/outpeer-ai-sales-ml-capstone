"""Research-only routing recommendation from the max predict_proba score.

Not used by the Streamlit demo or by any automated action. The 0.80 / 0.50
thresholds are illustrative and NOT validated: on unseen wording the saved
configuration rarely reaches 0.50 and never 0.72 or 0.80
(see reports/confidence_analysis.json). Any value outside [0, 1], NaN,
a non-number or a bool goes to a manager.
"""
import math
from numbers import Real

AUTO_CANDIDATE_THRESHOLD = 0.80
CONFIRM_THRESHOLD = 0.50


def decide_route(confidence):
    if isinstance(confidence, bool) or not isinstance(confidence, Real):
        return 'Передать менеджеру'
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return 'Передать менеджеру'
    if confidence >= AUTO_CANDIDATE_THRESHOLD:
        return 'Кандидат на автоматическую классификацию (после валидации)'
    if confidence >= CONFIRM_THRESHOLD:
        return 'Подтверждение менеджером'
    return 'Передать менеджеру'
