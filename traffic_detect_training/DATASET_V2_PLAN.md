# Dataset V2 Plan

## Goal

Rebuild the project around a cleaner 5-class detector and a safer OCR path.

Target classes:

- `vehicle`
- `person`
- `license_plate`
- `red_light`
- `green_light`

## Keep / Drop

Keep:

- `BDD100K`
  - Use only for `vehicle/person/red_light/green_light`
  - Do not use BDD images for OCR supervision
- `CCPD`
  - Use for `license_plate` detection
  - Use for OCR
  - Main source for Chinese plate crops
- `Indian plate dataset`
  - Use only for `license_plate` detection and OCR
- `European plate crops / EU-US plate images`
  - Use only for `license_plate` detection and OCR

Drop from the main detector training set:

- `VOC2007`
  - Domain gap is too large for this task
  - Keeps hurting visual quality
- `unlabeled / pseudo-label` branch
  - Do not mix into the first clean detector
- Any OCR sample with mojibake / broken charset

## Detector Split

Detector V2 should be built as:

- `BDD branch`
  - Supplies road-scene context classes
  - `vehicle/person/red_light/green_light`
- `Plate branch`
  - Supplies `license_plate`
  - CCPD + Indian + Europe + EU-US

Important:

- Do not force all 5 classes into every source
- Missing classes are normal
- What matters is that each class is clean where it exists

## OCR Split

OCR V2 should be built only from:

- CCPD
- Indian
- Europe / EU-US

Rules:

- Rebuild `charset.txt` from clean UTF-8 labels only
- If province-prefix encoding is still polluted, keep display text as alphanumeric tail for demo mode
- OCR demo should display text only when confidence is high enough

## Violation Logic

Image-mode violations:

- `red_light_violation_image`
  - `red_light` is present
  - a `vehicle` is inside configured stop/intersection ROI
- `jaywalking_image`
  - `person` is inside road ROI and outside crosswalk ROI
- `stop_line_violation_image`
  - `vehicle` overlaps configured stop-line ROI

Video-mode violations:

- `red_light_running`
- `wrong_way`
- `jaywalking`

Important:

- `wrong_way` is video-only
- Static image mode should only include instantaneous violations

## Training Order

1. Rebuild `prepared_v2_clean`
2. Train detector first
3. Evaluate per-class AP
4. Rebuild OCR charset and train OCR
5. Run image-demo and video-demo separately

## Display Policy

For demo output:

- Always draw all detected 5 classes
- Draw plate box separately
- Attach plate text only when:
  - plate detection confidence is high enough
  - OCR confidence is high enough
  - crop size is large enough

