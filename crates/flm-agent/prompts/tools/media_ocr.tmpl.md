---
name: media_ocr
description: Extract text and bounding boxes from an image with on-device hardware OCR
---

Extract text from an image using the on-device hardware OCR engine (accepts local file paths, photo-library asset URIs, or camera capture handles). Optional: `language_hint` (BCP-47, e.g. `"en-US"`). Returns the full `text`, per-block `confidence` and bounding boxes, `engine_name`, and `latency_ms`.
