---
name: ask_question
description: Ask the user one or more clarifying questions and wait for their answer
---

Ask the user one question (`question` + `options`) or a multi-question batch (`questions: [{id, header, question, options: [{label, description, is_recommended}], allow_multiple, allow_write_in, context_why}]`). Returns `selected_options`, `write_in_text`, `skipped`, and `per_question_answers`.
