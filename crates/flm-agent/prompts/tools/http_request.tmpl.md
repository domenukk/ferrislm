---
name: http_request
description: Send a REST HTTP request with any verb, headers, query params, and typed body
---

Send HTTP request (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`, `HEAD`, `OPTIONS`). Optional: `headers`, `query_params`, `body` (`{"kind":"json"|"text",...}` or form), `response_format` (`auto` default, `json`, `markdown_reader`, `raw_text`, `save_to_file`), `save_path`. Returns `status_code`, `headers`, body. Plain GET -> `http_fetch`; articles -> `web_fetch`.
