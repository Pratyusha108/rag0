# rag0

Full RAG pipeline in the browser. No API keys, no server, no data leaves your device.

![demo](demo.gif)
*Demo GIF -- record with the knowledge base loaded and a few queries*

## Why I built this

Every RAG tutorial out there assumes you have an OpenAI key and a Pinecone account. I wanted to see if the entire pipeline -- embedding, vector search, and text generation -- could run in a single browser tab with zero external dependencies. Turns out it can.

The embedding model (MiniLM) runs in ONNX via Transformers.js. Vector search is cosine similarity over float32 arrays. If your browser supports WebGPU, SmolLM2 handles generation. If not, the retrieved chunks are returned directly, which works surprisingly well for a curated knowledge base.

## How it works

```
  Question
     |
     v
 [ MiniLM Embedder ]  ~50ms per query
     |
     v                         +-----------------+
 [ Vector Store ] ----cosine---| Knowledge Base  |
     |              similarity | (pre-embedded)  |
     v                         +-----------------+
 [ Top-K Chunks ]
     |
     +--- WebGPU? ---> [ SmolLM2 LLM ] ---> Generated Answer
     |        no
     +---------------> [ Template ]    ---> Chunk-based Answer
```

1. **Embed** -- Your question gets converted to a 384-dimensional vector using all-MiniLM-L6-v2. Runs locally in the ONNX runtime that Transformers.js ships. About 50ms per query after warmup.

2. **Retrieve** -- Cosine similarity against pre-embedded knowledge base chunks. Sub-millisecond for small datasets. Top-K results above a 0.25 threshold get passed to the next stage.

3. **Generate** -- Two paths here. If the browser has WebGPU (Chromium 113+), SmolLM2-135M generates an answer conditioned on the retrieved context. If not, the system constructs an answer directly from the retrieved chunks. Both paths show sources and similarity scores.

## Tech stack

| Component | What | Size |
|-----------|------|------|
| Embeddings | all-MiniLM-L6-v2 via Transformers.js | ~23MB |
| Vector store | In-memory cosine similarity | ~0KB (runtime) |
| Generation | SmolLM2-135M via WebLLM | ~200MB (optional) |
| Caching | sessionStorage for KB embeddings | ~2-4MB |
| UI | Vanilla JS, zero frameworks | ~15KB |

## Getting started

```bash
git clone https://github.com/Pratyusha108/rag0.git
cd rag0
npx serve .
# open http://localhost:3000
```

Any static file server works. You need a server because ES modules don't load over `file://`.

## Customize it

Swap the knowledge base by editing `data/knowledge-base.json`. Each entry needs an `id`, `content`, and optional `metadata`:

```json
[
  {
    "id": "about",
    "content": "Your text here. This is what gets embedded and retrieved.",
    "metadata": { "topic": "background" }
  }
]
```

Clear sessionStorage after updating the KB so embeddings get recomputed: `sessionStorage.removeItem('rag0_kb_embeddings')`.

You can also adjust retrieval parameters in the pipeline constructor:

```js
const pipeline = new RAGPipeline({
  topK: 3,        // number of chunks to retrieve
  threshold: 0.25 // minimum similarity score
});
```

## Tradeoffs and known limits

Being honest about what this is and isn't:

- **SmolLM2 is tiny.** 135M parameters. Answers are coherent but not GPT-4 quality. It occasionally hallucinates or repeats itself. Good enough for a focused knowledge base, not for open-domain QA.
- **First load downloads ~200MB** for the LLM weights (if WebGPU is available). The embedding model is another ~23MB. Both get browser-cached after the first load.
- **WebGPU is Chromium-only** right now. Firefox and Safari fall back to template mode. Template mode still uses full vector retrieval, just skips the generation step.
- **Vector store is in-memory.** Fine for 10-100 documents. You'd want an index (HNSW, IVF) for anything larger.
- **This is a proof-of-concept.** It proves the pipeline works client-side. For production, you'd want a real vector database, a bigger model, and proper chunking strategy.

## Browser support

| Browser | Embeddings | Vector Search | LLM Generation |
|---------|-----------|---------------|----------------|
| Chrome 113+ | Yes | Yes | Yes (WebGPU) |
| Edge 113+ | Yes | Yes | Yes (WebGPU) |
| Firefox | Yes | Yes | No (template fallback) |
| Safari | Yes | Yes | No (template fallback) |
| Mobile Chrome | Yes | Yes | Varies by device |

## Project structure

```
rag0/
  src/
    embedder.js      # MiniLM embedding via Transformers.js
    vectorstore.js   # cosine similarity search + sessionStorage cache
    generator.js     # WebGPU LLM generation + template fallback
    pipeline.js      # orchestrator: embed -> retrieve -> generate
    ui.js            # chat interface controller
  data/
    knowledge-base.json
  index.html         # demo page
  style.css
```

## License

MIT
