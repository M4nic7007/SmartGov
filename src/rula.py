
def rula_score_example(trunk_incl_deg: float, shoulder_align_deg: float, head_tilt_deg: float) -> int:
    score = 1
    if trunk_incl_deg > 10: score += 2
    if shoulder_align_deg > 5: score += 2
    if head_tilt_deg > 5: score += 1
    return min(score, 7)
