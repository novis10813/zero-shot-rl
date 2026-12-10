"""Plain-language names and meanings of the key rules of the seed-1000 ANFIS (report section 2.1).

Written by hand from the IF terms, the THEN slopes and the measurements of ``semantic.py``. Keys are
(task, rank tuple); the rank tuple is the term rank per sensor (height, upright, velocity, angmomentum).
"""

MEANINGS = {
    ("stand", "2-0-0-0"): (
        "be tall",
        "When the torso is high (around 1.5 m), a little tilted and slow: the higher the better (+6 per m), "
        "and being more upright also helps. It is never the strongest rule, but it carries the standing behavior.",
    ),
    ("stand", "1-1-1-0"): (
        "upright at normal height",
        "When standing at normal height, upright, at moderate speed: height earns points (+3.7 per m), but being "
        "more upright loses points (-1.2 per unit). It is the most active stand rule, yet removing it changes nothing.",
    ),
    ("stand", "1-0-0-0"): (
        "fallback for tilted and slow",
        "When somewhat tilted and slow: height, uprightness and a little speed all earn points. It acts as a fallback rule.",
    ),
    ("walk", "1-1-2-0"): (
        "stay tall and go forward",
        "When at normal height, upright and moving forward: the higher and the faster the better (+8.2 per m, "
        "+0.72 per m/s). It is the strongest rule in 82% of states and the only key walk rule that rewards speed; "
        "without it the walker stands but stops walking.",
    ),
    ("walk", "1-1-1-0"): (
        "slow-down counterweight",
        "When moving at a moderate speed: speed loses points (-1.7 per m/s). A small counterweight, the strongest "
        "rule in only 5% of states.",
    ),
    ("walk", "1-0-2-0"): (
        "straighten up when moving fast",
        "When moving fast with the torso tilted: height and straightening up earn points (+1.9 per unit upright), "
        "speed loses a little. Without it the walker still moves fast, but lower and more tilted.",
    ),
    ("run", "1-1-1-1"): (
        "tall and upright at moderate speed",
        "When at normal height, upright and at moderate speed: being upright (+2.8 per unit) and tall (+4.3 per m) "
        "earn points, speed barely matters.",
    ),
    ("run", "0-1-1-0"): (
        "fallen",
        "When the torso is low (around 0.5 m): the score is negative there. It marks being down.",
    ),
    ("run", "1-1-2-1"): (
        "tall when running fast",
        "When at normal height, upright and fast: height earns points (+6.5 per m) and speed a little (+0.36 per m/s). "
        "It is the most active run rule (strongest in 44% of states).",
    ),
    ("run", "1-1-0-1"): (
        "tall when slow",
        "When slow: height earns points (+6.6 per m) and speed loses a little (-0.66 per m/s).",
    ),
    ("flip", "2-0-2-1"): (
        "fast while inverted",
        "When high, tilted or upside down, and moving fast: speed earns points (+1.2 per m/s) and being upright "
        "loses points. Its spin condition is narrow (78 +- 10).",
    ),
    ("flip", "1-0-2-1"): (
        "mid-height inverted and fast",
        "When at middle height, tilted and moving fast: the score is negative there (-2.8), and being upright and "
        "speed both lose points. A mild penalty rule.",
    ),
    ("flip", "2-0-1-1"): (
        "high while inverted",
        "When high and tilted or upside down, at moderate speed: the higher the better (+8.7 per m), and being upright "
        "loses points (-2.9 per unit). Without it the walker essentially stops flipping.",
    ),
}
