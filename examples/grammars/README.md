# PrismML constrained-generation example

The pinned PrismML commit used by this project has a `grammar` field on its chat-completions request schema. The source also exposes lazy grammar and trigger options. This GBNF file is intended for that runtime, not as a TernaryPEFT inference feature.

The grammar accepts either a neutral answer or one outer emotion wrapper with one of the 18 known labels. A finite-state `safe-char` rule prevents the exact opening-prefix and closing-tag strings inside payload text, so generated nesting and unmatched markup are rejected. Other angle-bracket content is allowed. As with all constrained decoding, use it only in an explicit formatting mode; it is a syntax constraint and does not determine whether an emotion is semantically appropriate.

Example request (read the file as UTF-8 and place its contents in the JSON string):

```json
{
  "model": "ternarypeft-bonsai",
  "messages": [{"role": "user", "content": "Answer naturally; neutral is valid, and tag only an appropriate reaction."}],
  "temperature": 0,
  "stream": true,
  "grammar": "root ::= neutral | tagged\nneutral ::= safe-char*\n..."
}
```

This example has not yet been run against live generation on the pinned model. The exact server request field is confirmed in the pinned PrismML source at `tools/server/server-schema.cpp`; a runtime generation test remains a GPU-session item.
