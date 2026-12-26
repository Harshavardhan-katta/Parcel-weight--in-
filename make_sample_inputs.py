from pathlib import Path

import cv2
import numpy as np


OUTPUT_DIR = Path(__file__).parent / "sample_inputs"
SCENES = [
    ("front", (455, 560, 895, 725), "FRONT"),
    ("left", (530, 650, 830, 815), "LEFT"),
    ("right", (485, 770, 785, 935), "RIGHT"),
    ("back", (430, 890, 870, 1055), "BACK"),
]

OUTPUT_DIR.mkdir(exist_ok=True)
for side, (x1, y1, x2, y2), label in SCENES:
    image = np.full((1280, 960, 3), 120, dtype=np.uint8)

    # White A4 reference sheet (280 x 396 px) and a parcel face.
    cv2.rectangle(image, (50, 100), (330, 496), (255, 255, 255), -1)
    cv2.rectangle(image, (50, 100), (330, 496), (190, 190, 190), 2)
    cv2.rectangle(image, (x1, y1), (x2, y2), (84, 128, 176), -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), (42, 72, 112), 5)

    for y in range(y1 + 24, y2, 45):
        cv2.line(image, (x1 + 10, y), (x2 - 10, y), (110, 153, 194), 2)
    cv2.putText(
        image, label, (x1 + 18, y1 + 100), cv2.FONT_HERSHEY_SIMPLEX,
        1.3, (255, 255, 255), 3, cv2.LINE_AA,
    )

    cv2.imwrite(str(OUTPUT_DIR / f"{side}.png"), image)