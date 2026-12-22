OptoMatKG information extraction | v1.1

This protocol supports new extraction runs using the archived JSON structure. The original prompt, model snapshot and decoding settings used for the published graph are unavailable. This prompt cannot verify the historical extraction settings.

From the repository root, run python construction/extract.py INPUT.json for an offline input check. INPUT.json must contain a nonempty string named "query" with the article text. Only prompt.txt and the query text are sent as messages. Existing extraction outputs are excluded.

To run inference, configure DASHSCOPE_BASE_URL and DASHSCOPE_API_KEY and add --send after checking permissions and cost. Use --model to select a supported snapshot. The default qwen-plus is an alias. Exact quotation checks alone cannot establish factual accuracy.
