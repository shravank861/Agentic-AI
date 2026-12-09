# RAG chunking

Chunking splits long text so retrieval can find focused passages.

## Fixed-size

Split by character or token count. Fast baseline; may cut mid-sentence.

## Recursive

Split on paragraphs, then lines, then spaces until chunks fit a max size.

## Structure-based

Split on headings (Markdown), HTML tags, or code blocks.
